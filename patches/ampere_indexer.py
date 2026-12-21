# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 (Ampere / CMP 170HX) BF16 DSA sparse-attention indexer for Mistral Large 5.

Replaces DeepGEMM's SM90/SM100 FP8/FP4 MQA-logits kernels with pure-BF16 Triton
kernels using SM80 BF16 Tensor Cores (`tl.dot`), paired with vLLM's SM80
`top_k_per_row_prefill` and `ampere.topk.decode_topk` radix selectors.
Supports arbitrary `num_heads <= 16` (Nano H=4, Flash H=8), `head_dim=128`,
ragged multi-sequence prefill, paged decode (including flattened MTP), and
CUDA Graph capture.
"""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config_or_none
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import (
    decode_topk,
    workspace_bytes,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.worker.workspace import current_workspace_manager

# Keys processed per Triton CTA (4 tiles of 64 keys -> <= 4096 grid.y at 1M ctx).
_TILE_N = 64
_TILES_PER_CTA = 4
_KEYS_PER_CTA = _TILE_N * _TILES_PER_CTA


def use_sm80_bf16_indexer() -> bool:
    """Whether Mistral Large 5 should use the SM80 BF16 DSA indexer path."""
    return current_platform.is_cuda() and current_platform.is_device_capability(80)


@triton.jit
def _write_bf16_k_cache_kernel(
    k_ptr,
    k_stride0,
    kv_cache_ptr,
    cache_block_stride,
    cache_slot_stride,
    slot_mapping_ptr,
    block_size,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    in_blk = slot % block_size
    d = tl.arange(0, HEAD_DIM)
    vals = tl.load(k_ptr + tok.to(tl.int64) * k_stride0 + d)
    dst = kv_cache_ptr + blk * cache_block_stride + in_blk * cache_slot_stride + d
    tl.store(dst, vals)


def write_bf16_indexer_k_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter BF16 keys `[T, D]` into paged `[num_blocks, block_size, D]`."""
    num_tokens, head_dim = k.shape
    if num_tokens == 0:
        return
    assert kv_cache.ndim == 3 and kv_cache.shape[2] == head_dim
    assert k.dtype == kv_cache.dtype == torch.bfloat16
    assert k.stride(1) == 1 and kv_cache.stride(2) == 1
    block_size = kv_cache.shape[1]
    _write_bf16_k_cache_kernel[(num_tokens,)](
        k,
        k.stride(0),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        slot_mapping,
        block_size,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


@triton.jit
def _gather_bf16_k_cache_kernel(
    kv_cache_ptr,
    cache_block_stride,
    cache_slot_stride,
    out_ptr,
    out_stride0,
    block_table_ptr,
    bt_stride0,
    cu_seq_lens_ptr,
    block_size,
    HEAD_DIM: tl.constexpr,
    GATHER_TILE: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    start = tl.load(cu_seq_lens_ptr + req).to(tl.int64)
    end = tl.load(cu_seq_lens_ptr + req + 1).to(tl.int64)
    seq_len = end - start
    base_pos = tile * GATHER_TILE
    if base_pos >= seq_len:
        return
    d = tl.arange(0, HEAD_DIM)
    bt_row = block_table_ptr + req * bt_stride0
    for i in tl.static_range(GATHER_TILE):
        pos = base_pos + i
        if pos < seq_len:
            blk = tl.load(bt_row + (pos // block_size)).to(tl.int64)
            in_blk = pos % block_size
            vals = tl.load(
                kv_cache_ptr + blk * cache_block_stride + in_blk * cache_slot_stride + d
            )
            tl.store(out_ptr + (start + pos) * out_stride0 + d, vals)


def gather_bf16_indexer_k_cache(
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    max_seq_len: int,
) -> None:
    """Gather paged BF16 keys into contiguous `[total_kv, head_dim]`."""
    num_reqs = cu_seq_lens.shape[0] - 1
    if num_reqs <= 0 or max_seq_len <= 0:
        return
    head_dim = kv_cache.shape[2]
    block_size = kv_cache.shape[1]
    gather_tile = 64
    _gather_bf16_k_cache_kernel[(num_reqs, cdiv(max_seq_len, gather_tile))](
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        out,
        out.stride(0),
        block_table,
        block_table.stride(0),
        cu_seq_lens,
        block_size,
        HEAD_DIM=head_dim,
        GATHER_TILE=gather_tile,
        num_warps=4,
    )


@triton.jit
def _bf16_ragged_mqa_logits_kernel(
    q_ptr,
    q_s0,
    q_s1,
    k_ptr,
    k_s0,
    w_ptr,
    w_s0,
    ks_ptr,
    ke_ptr,
    out_ptr,
    out_s0,
    out_width,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cta_n = tl.program_id(1).to(tl.int64)
    ks = tl.load(ks_ptr + row).to(tl.int64)
    ke = tl.load(ke_ptr + row).to(tl.int64)
    row_len = ke - ks
    cta_base = cta_n * (TILE_N * TILES_PER_CTA)
    if cta_base >= row_len:
        return

    # Pad heads to 16 for SM80 BF16 tl.dot ([64, 128] @ [128, 16] -> [64, 16]).
    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, HEAD_DIM)
    h_mask = h_offs < NUM_HEADS

    q_ptrs = q_ptr + row * q_s0 + h_offs[:, None].to(tl.int64) * q_s1 + d_offs[None, :]
    q_pad = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q_t = tl.trans(q_pad)  # [HEAD_DIM, 16]

    w_pad = tl.load(w_ptr + row * w_s0 + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    n_local = tl.arange(0, TILE_N)
    for t in tl.static_range(TILES_PER_CTA):
        base_n = cta_base + t * TILE_N
        if base_n < row_len:
            n_offs = base_n + n_local
            n_mask = n_offs < row_len
            k_ptrs = k_ptr + (ks + n_offs)[:, None] * k_s0 + d_offs[None, :]
            k_tile = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(k_tile, q_t, out_dtype=tl.float32)  # [TILE_N, 16]
            logits = tl.sum(tl.maximum(scores, 0.0) * w_pad[None, :], axis=1)
            logits = tl.where(n_mask, logits, -float("inf"))
            store_mask = n_offs < out_width
            tl.store(out_ptr + row * out_s0 + n_offs, logits, mask=store_mask)


@triton.jit
def _bf16_paged_mqa_logits_kernel(
    q_ptr,
    q_s0,
    q_s1,
    kv_cache_ptr,
    cache_block_stride,
    cache_slot_stride,
    w_ptr,
    w_s0,
    seq_lens_ptr,
    block_table_ptr,
    bt_s0,
    out_ptr,
    out_s0,
    out_width,
    block_size,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cta_n = tl.program_id(1).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    cta_base = cta_n * (TILE_N * TILES_PER_CTA)
    if cta_base >= seq_len:
        return

    h_offs = tl.arange(0, 16)
    d_offs = tl.arange(0, HEAD_DIM)
    h_mask = h_offs < NUM_HEADS

    q_ptrs = q_ptr + row * q_s0 + h_offs[:, None].to(tl.int64) * q_s1 + d_offs[None, :]
    q_pad = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0).to(tl.bfloat16)
    q_t = tl.trans(q_pad)  # [HEAD_DIM, 16]

    w_pad = tl.load(w_ptr + row * w_s0 + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    n_local = tl.arange(0, TILE_N)
    bt_row_ptr = block_table_ptr + row * bt_s0
    for t in tl.static_range(TILES_PER_CTA):
        base_n = cta_base + t * TILE_N
        if base_n < seq_len:
            n_offs = base_n + n_local
            n_mask = n_offs < seq_len
            blks = tl.load(bt_row_ptr + (n_offs // block_size), mask=n_mask, other=0).to(tl.int64)
            in_blks = n_offs % block_size
            k_ptrs = (
                kv_cache_ptr
                + blks[:, None] * cache_block_stride
                + in_blks[:, None] * cache_slot_stride
                + d_offs[None, :]
            )
            k_tile = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.bfloat16)
            scores = tl.dot(k_tile, q_t, out_dtype=tl.float32)  # [TILE_N, 16]
            logits = tl.sum(tl.maximum(scores, 0.0) * w_pad[None, :], axis=1)
            logits = tl.where(n_mask, logits, -float("inf"))
            store_mask = n_offs < out_width
            tl.store(out_ptr + row * out_s0 + n_offs, logits, mask=store_mask)


def bf16_ragged_mqa_logits(
    q: torch.Tensor,
    k_flat: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Compute FP32 ragged MQA logits `[rows, round_up(max_seqlen_k, 16)]`."""
    rows, num_heads, head_dim = q.shape
    assert num_heads <= 16, f"Expected num_heads <= 16, got {num_heads}"
    width = round_up(max(max_seqlen_k, 1), 16)
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or max_seqlen_k <= 0:
        return logits
    grid = (rows, cdiv(max_seqlen_k, _KEYS_PER_CTA))
    _bf16_ragged_mqa_logits_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        k_flat,
        k_flat.stride(0),
        weights,
        weights.stride(0),
        ks,
        ke,
        logits,
        logits.stride(0),
        width,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        TILE_N=_TILE_N,
        TILES_PER_CTA=_TILES_PER_CTA,
        num_warps=4,
    )
    return logits


def bf16_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Compute FP32 paged MQA logits `[rows, round_up(max_model_len, 256)]`."""
    rows, num_heads, head_dim = q.shape
    assert num_heads <= 16, f"Expected num_heads <= 16, got {num_heads}"
    width = round_up(max(max_model_len, 1), 256)
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or max_model_len <= 0:
        return logits
    grid = (rows, cdiv(max_model_len, _KEYS_PER_CTA))
    _bf16_paged_mqa_logits_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        weights,
        weights.stride(0),
        seq_lens,
        block_table,
        block_table.stride(0),
        logits,
        logits.stride(0),
        width,
        kv_cache.shape[1],
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        TILE_N=_TILE_N,
        TILES_PER_CTA=_TILES_PER_CTA,
        num_warps=4,
    )
    return logits


def _reserve_profile_memory(
    device: torch.device,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
) -> None:
    current_workspace_manager().get_simultaneous(
        ((total_seq_lens, head_dim), torch.bfloat16),
    )
    cfg = get_current_vllm_config_or_none()
    max_decode_tokens = 0
    if cfg is not None:
        max_decode_tokens = min(
            cfg.scheduler_config.max_num_seqs,
            cfg.scheduler_config.max_num_batched_tokens,
        ) * (1 + cfg.num_speculative_tokens)
    decode_row_bytes = round_up(
        max_model_len, 256
    ) * torch.float32.itemsize + workspace_bytes(
        max_model_len, topk_indices_buffer.shape[1]
    )
    logits_bytes = max(
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        max_decode_tokens * decode_row_bytes,
    )
    _ = torch.empty(logits_bytes, dtype=torch.uint8, device=device)


@eager_break_during_capture
def mistral_large5_ampere_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    """SM80 BF16 indexer op: write K cache, compute prefill/decode MQA logits,
    and fill `topk_indices_buffer` in place."""
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        _reserve_profile_memory(
            hidden_states.device,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
        )
        return topk_indices_buffer

    metadata = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    assert isinstance(metadata, DeepseekV32IndexerMetadata)

    # 1. Insert BF16 keys into paged indexer K cache.
    write_bf16_indexer_k_cache(k, kv_cache, metadata.slot_mapping)

    num_tokens = hidden_states.shape[0]
    topk_indices_buffer[:num_tokens] = -1

    # 2. Prefill chunks: gather BF16 keys -> ragged BF16 MQA logits -> top-k.
    if metadata.num_prefills > 0:
        prefill = metadata.prefill
        assert prefill is not None
        for chunk in prefill.chunks:
            row_start, row_end = chunk.token_start, chunk.token_end
            topk = topk_indices_buffer[row_start:row_end, :topk_tokens]
            if chunk.local_total_seq_lens == 0 or row_end == row_start:
                continue
            (k_flat,) = current_workspace_manager().get_simultaneous(
                ((chunk.local_total_seq_lens, head_dim), torch.bfloat16),
            )
            gather_bf16_indexer_k_cache(
                kv_cache,
                k_flat,
                chunk.block_table,
                chunk.local_cu_seq_lens,
                chunk.max_seqlen_k,
            )
            row_ks = chunk.cu_seqlen_ks
            row_ke = chunk.cu_seqlen_ke
            step = dense_logits_rows(chunk.max_seqlen_k)
            for sub in range(0, row_end - row_start, step):
                rows = slice(sub, min(sub + step, row_end - row_start))
                tokens = slice(row_start + rows.start, row_start + rows.stop)
                logits = bf16_ragged_mqa_logits(
                    q[tokens].contiguous(),
                    k_flat,
                    weights[tokens].contiguous(),
                    row_ks[rows],
                    row_ke[rows],
                    chunk.max_seqlen_k,
                )
                row_ends = (row_ke[rows] - row_ks[rows]).to(torch.int32)
                ops.top_k_per_row_prefill(
                    logits,
                    torch.zeros_like(row_ends),
                    row_ends,
                    topk[rows],
                    logits.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )
                del logits

    # 3. Decode tokens (leading rows `[0 : num_decode_tokens]`): paged BF16 -> decode_topk.
    if metadata.num_decodes > 0:
        decode = metadata.decode
        assert decode is not None
        rows = metadata.num_decode_tokens
        row_lens = decode.seq_lens[:rows].reshape(-1).to(torch.int32).contiguous()
        block_table = decode.block_table[:rows]
        logits = bf16_paged_mqa_logits(
            q[:rows].contiguous(),
            kv_cache,
            weights[:rows].contiguous(),
            row_lens,
            block_table,
            max_model_len,
        )
        decode_topk(logits, row_lens, topk_indices_buffer[:rows, :topk_tokens])
        del logits

    return topk_indices_buffer


def _mistral_large5_ampere_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="mistral_large5_ampere_sparse_attn_indexer",
    op_func=mistral_large5_ampere_sparse_attn_indexer,
    mutates_args=["kv_cache", "topk_indices_buffer"],
    fake_impl=_mistral_large5_ampere_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


class MistralAmpereSparseAttnIndexer(nn.Module):
    """Drop-in SM80 replacement for `SparseAttnIndexer` in `MistralLarge5Indexer`."""

    def __init__(
        self,
        k_cache: nn.Module,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
    ) -> None:
        super().__init__()
        self.k_cache = k_cache
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer

    def forward(
        self,
        hidden_states: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return torch.ops.vllm.mistral_large5_ampere_sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q,
            k,
            weights,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
        )
