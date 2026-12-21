#!/usr/bin/env python3
"""Idempotent anchored SM80 patcher for Mistral5-NemoChonk-Preview vLLM fork.

Applies 10 surgical patches (saving `.orig` backups and AST-validating every file):
  1. `models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py`:
     - Relax `get_min_capability()` from 90 -> 80.
     - On SM80, auto-override Nano's MXFP8-trunk checkpoint to BF16 trunk
       (`mistral_bf16_mxfp4_mxfp8_routed_experts`) since disk weights are BF16.
     - On SM80, route `RoutedExperts` to `Mxfp4MoEMethod` (Humming W4A16).
  2. `model_executor/models/config.py` (`MistralLarge5ForCausalLMConfig`):
     - On SM80, default `cache_dtype="bfloat16"` (instead of `fp8_ds_mla`),
       default `kernel_config.moe_backend="humming"` (enables Humming W4A16
       `CLAMPED_RELU2_NO_MUL`), and set `dsa_fp8_indexer=False` on text/draft.
  3. `models/mistral/mistral_large5/nvidia/indexer.py`:
     - On SM80, store indexer K cache as BF16 and dispatch `MistralLarge5Indexer`
       to `MistralAmpereSparseAttnIndexer` (pure-BF16 Triton MQA logits + SM80 top-k).
  4. `v1/attention/backends/mla/indexer.py`:
     - Guard DeepGEMM `get_paged_mqa_logits_metadata` with `is_deep_gemm_supported()`.
     - On SM80, flatten multi-token decode (`next_n > 1`) into 1-to-1 decode rows.
  5. `models/mistral/mistral_large5/nvidia/sparse_mqa.py`:
     - Allow SM80 (`capability.major in (8, 9, 10)`) for BF16 Triton sparse-MQA.
  6. `config/reasoning.py`:
     - Resolve special tokens (e.g. Mistral `[THINK]`/`[/THINK]` IDs 34/35) via
       `convert_tokens_to_ids` instead of splitting them into ASCII pieces.
  7. `models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py` +
     `sparse_mqa_triton.py`:
     - Enable bit-exact SM80 software E4M3FN Triton pack/unpack for `fp8_ds_mla`
       KV cache (`write_fp8_rows`, `triton_sparse_mqa_fp8_fwd`,
       `triton_sparse_mqa_fp8_gather_bf16`) without `tl.float8e4nv`.
  8. `models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py` +
     `ml5_marlin_mxfp8.py`:
     - Opt-in `VLLM_ML5_SM80_DENSE_FP8=marlin` SM80 Marlin W8A16 MXFP8 for
       eligible dense linears (strictly preserving `embed_tokens`, `lm_head`,
       vision tower, router `gate`, `indexer`, `conv1d`, `w_decay_beta` in BF16).
  9. `models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py` +
     `ml5_fitq_moe.py`:
     - Opt-in SM80 FITQ 1.0 (`t3`) 2-matrix Clamped-ReLU^2 variable-width (`I_e`)
       MoE routing when `VLLM_ML5_FITQ_DIR` or `<model>/fitq_t3/manifest.json`
       covers a `RoutedExperts` layer (zero effect when absent).
 10. `models/mistral/mistral_large5/nvidia/mtp.py`:
     - Skip throwaway `VocabParallelEmbedding` / `ParallelLMHead` allocations
       during `MistralLarge5MTP` init (`has_own_embed_tokens = has_own_lm_head = False`,
       immediately aliased from target by `load_eagle_model`), eliminating the
       ~2.75 GiB/GPU load-time VRAM spike on Flash-422B.
"""
from __future__ import annotations

import ast
import shutil
import sys
from pathlib import Path


def load_orig(path: Path) -> str:
    orig = path.with_suffix(path.suffix + ".orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    return orig.read_text(encoding="utf-8")


def replace_once(src: str, old: str, new: str, *, tag: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"[{tag}] expected anchor count=1, got {count}")
    return src.replace(old, new, 1)


def write_validated(path: Path, content: str, *, tag: str) -> None:
    ast.parse(content, filename=str(path))
    path.write_text(content, encoding="utf-8")
    print(f"[PATCH OK] {tag}: {path}")


def patch_mxfp4_routed_experts(vllm_root: Path) -> None:
    p = vllm_root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py"
    src = load_orig(p)

    # 1a. Relax min capability 90 -> 80
    src = replace_once(
        src,
        """    @classmethod
    def get_min_capability(cls) -> int:
        return 90""",
        """    @classmethod
    def get_min_capability(cls) -> int:
        return 80""",
        tag="mxfp4_routed_experts:min_cap",
    )

    # 1b. On SM80, redirect packed-MXFP4 checkpoints to BF16-trunk config
    src = replace_once(
        src,
        """        quantization = hf_quant_cfg.get("quantization") or {}
        if user_quant is None and bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        ):
            return cls.get_name()
        return None""",
        """        quantization = hf_quant_cfg.get("quantization") or {}
        if user_quant is None and bool(
            quantization.get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        ):
            if current_platform.is_cuda() and current_platform.is_device_capability(80):
                return ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
            return cls.get_name()
        return None""",
        tag="mxfp4_routed_experts:sm80_override",
    )

    # 1c. On SM80, route RoutedExperts to FITQ (when manifest matches) or Mxfp4MoEMethod (Humming W4A16)
    src = replace_once(
        src,
        """        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if current_platform.is_device_capability(90):
                if self.packed_routed_experts:
                    return Mxfp4MoEMethod(moe=layer.moe_config)
                return MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)""",
        """        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if current_platform.is_cuda() and current_platform.is_device_capability(80):
                from vllm.models.mistral.mistral_large5.nvidia.ml5_fitq_moe import (
                    maybe_ml5_fitq_moe_method,
                )

                fitq_method = maybe_ml5_fitq_moe_method(layer.moe_config, prefix)
                if fitq_method is not None:
                    return fitq_method
            if current_platform.is_device_capability(90) or (
                current_platform.is_cuda()
                and current_platform.is_device_capability(80)
                and self.packed_routed_experts
            ):
                if self.packed_routed_experts:
                    return Mxfp4MoEMethod(moe=layer.moe_config)
                return MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)""",
        tag="mxfp4_routed_experts:sm80_moe",
    )

    # 1d. Opt-in SM80 Marlin W8A16 MXFP8 for eligible dense linears (VLLM_ML5_SM80_DENSE_FP8=marlin)
    src = replace_once(
        src,
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)""",
        """    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            from vllm.models.mistral.mistral_large5.nvidia.ml5_marlin_mxfp8 import (
                maybe_get_sm80_dense_quant_method,
            )

            sm80_method = maybe_get_sm80_dense_quant_method(layer, prefix)
            if sm80_method is not None:
                return sm80_method
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)""",
        tag="mxfp4_routed_experts:sm80_dense_marlin",
    )

    write_validated(p, src, tag="mxfp4_routed_experts.py")


def patch_models_config(vllm_root: Path) -> None:
    p = vllm_root / "model_executor/models/config.py"
    src = load_orig(p)

    src = replace_once(
        src,
        """        if getattr(text_config, "index_topk", None):
            _set_deepseek_indexer_logits_dtype(vllm_config)
            # Default to fp8_ds_mla KV cache for MistralLarge5 DSA layers to
            # halve KV-cache footprint with matching accuracy; pass
            # --kv-cache-dtype to override.
            if cache_config.cache_dtype == "auto":
                cache_config.cache_dtype = "fp8_ds_mla"
                logger.info_once("Using fp8_ds_mla kv-cache for MistralLarge5 DSA")
            if not cache_config.user_specified_block_size:
                cache_config.block_size = 64""",
        """        is_sm80 = current_platform.is_cuda() and current_platform.is_device_capability(80)
        if is_sm80:
            if kernel_config.moe_backend == "auto":
                kernel_config.moe_backend = "humming"
                logger.info_once(
                    "MistralLarge5 on SM80: defaulting moe_backend='humming' "
                    "(W4A16 MXFP4 + CLAMPED_RELU2_NO_MUL)."
                )
            if getattr(text_config, "dsa_fp8_indexer", None) is not False:
                text_config.dsa_fp8_indexer = False
                text_config.index_kv_dtype = "bf16"
            spec_cfg = vllm_config.speculative_config
            if spec_cfg is not None and spec_cfg.draft_model_config is not None:
                draft_text = spec_cfg.draft_model_config.hf_text_config
                if getattr(draft_text, "dsa_fp8_indexer", None) is not False:
                    draft_text.dsa_fp8_indexer = False
                    draft_text.index_kv_dtype = "bf16"
        if getattr(text_config, "index_topk", None):
            _set_deepseek_indexer_logits_dtype(vllm_config)
            # Default to fp8_ds_mla KV cache on SM90+, bfloat16 on SM80.
            if cache_config.cache_dtype == "auto":
                if is_sm80:
                    cache_config.cache_dtype = "bfloat16"
                    logger.info_once(
                        "MistralLarge5 on SM80: defaulting kv-cache to bfloat16."
                    )
                else:
                    cache_config.cache_dtype = "fp8_ds_mla"
                    logger.info_once("Using fp8_ds_mla kv-cache for MistralLarge5 DSA")
            if not cache_config.user_specified_block_size:
                cache_config.block_size = 64""",
        tag="models/config.py:sm80_defaults",
    )

    write_validated(p, src, tag="model_executor/models/config.py")


def patch_ml5_indexer(vllm_root: Path) -> None:
    p = vllm_root / "models/mistral/mistral_large5/nvidia/indexer.py"
    src = load_orig(p)

    # 3a. indexer_cache_row returns BF16 on SM80
    src = replace_once(
        src,
        """def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    \"\"\"Elements per token of the indexer key cache and their dtype.\"\"\"
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16""",
        """def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    \"\"\"Elements per token of the indexer key cache and their dtype.\"\"\"
    from vllm.models.mistral.mistral_large5.nvidia.ampere_indexer import (
        use_sm80_bf16_indexer,
    )

    head_dim = config.index_head_dim
    if use_sm80_bf16_indexer():
        return head_dim, torch.bfloat16
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16""",
        tag="ml5_indexer:cache_row",
    )

    # 3b. MistralLarge5Indexer uses BF16 + MistralAmpereSparseAttnIndexer on SM80
    src = replace_once(
        src,
        """        self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )""",
        """        from vllm.models.mistral.mistral_large5.nvidia.ampere_indexer import (
            MistralAmpereSparseAttnIndexer,
            use_sm80_bf16_indexer,
        )

        self._use_sm80_ampere = use_sm80_bf16_indexer()
        self.is_fp8 = False if self._use_sm80_ampere else getattr(config, "dsa_fp8_indexer", True)
        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )""",
        tag="ml5_indexer:is_fp8",
    )

    src = replace_once(
        src,
        """        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            "ue8m0",
            self.topk_tokens,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            max_total_seq_len,
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fused_fp8,
            skip_topk_buffer_clear=self.use_fused_fp8,
        )""",
        """        if self._use_sm80_ampere:
            self.indexer_op = MistralAmpereSparseAttnIndexer(
                self.k_cache,
                self.topk_tokens,
                self.head_dim,
                vllm_config.model_config.max_model_len,
                max_total_seq_len,
                topk_indices_buffer,
            )
        else:
            self.indexer_op = SparseAttnIndexer(
                self.k_cache,
                self.quant_block_size,
                "ue8m0",
                self.topk_tokens,
                self.head_dim,
                vllm_config.model_config.max_model_len,
                max_total_seq_len,
                topk_indices_buffer,
                skip_k_cache_insert=self.use_fused_fp8,
                skip_topk_buffer_clear=self.use_fused_fp8,
            )""",
        tag="ml5_indexer:ampere_op",
    )

    write_validated(p, src, tag="mistral_large5/nvidia/indexer.py")


def patch_mla_indexer_metadata(vllm_root: Path) -> None:
    p = vllm_root / "v1/attention/backends/mla/indexer.py"
    src = load_orig(p)

    # 4a. Import is_deep_gemm_supported
    src = replace_once(
        src,
        """from vllm.utils.deep_gemm import (
    get_num_sms,
    get_paged_mqa_logits_metadata,
    get_paged_mqa_page_sizes,
    has_deep_gemm,
    native_next_n_supported,
)""",
        """from vllm.utils.deep_gemm import (
    get_num_sms,
    get_paged_mqa_logits_metadata,
    get_paged_mqa_page_sizes,
    has_deep_gemm,
    is_deep_gemm_supported,
    native_next_n_supported,
)""",
        tag="mla_indexer:import",
    )

    # 4b. Flatten multi-token decode on SM80 so decode rows are always 1-to-1
    src = replace_once(
        src,
        """def _supports_native_decode(next_n: int) -> bool:
    \"\"\"Whether decode can pass `next_n` Q rows per request to the kernel
    instead of flattening to one single-token row per query, which re-reads
    the KV tile once per row.
    \"\"\"
    if not (current_platform.is_cuda() and has_deep_gemm()):
        return next_n in (1, 2)""",
        """def _supports_native_decode(next_n: int) -> bool:
    \"\"\"Whether decode can pass `next_n` Q rows per request to the kernel
    instead of flattening to one single-token row per query, which re-reads
    the KV tile once per row.
    \"\"\"
    if current_platform.is_cuda() and current_platform.is_device_capability(80):
        return next_n == 1
    if not (current_platform.is_cuda() and is_deep_gemm_supported()):
        return next_n in (1, 2)""",
        tag="mla_indexer:native_decode",
    )

    # 4c. Guard DeepGEMM schedule builder in build() and update_for_draft()
    src = replace_once(
        src,
        """            # DeepGEMM is required for the paged MQA logits on CUDA devices
            schedule_metadata = self.scheduler_metadata_buffer
            if current_platform.is_cuda() and has_deep_gemm():""",
        """            # DeepGEMM is required for the paged MQA logits on SM90+ CUDA devices
            schedule_metadata = self.scheduler_metadata_buffer
            if current_platform.is_cuda() and is_deep_gemm_supported():""",
        tag="mla_indexer:build_schedule",
    )

    src = replace_once(
        src,
        """        if current_platform.is_cuda() and has_deep_gemm():
            # One slot per SM: drafts decode one token, so no KV multicast.""",
        """        if current_platform.is_cuda() and is_deep_gemm_supported():
            # One slot per SM: drafts decode one token, so no KV multicast.""",
        tag="mla_indexer:draft_schedule",
    )

    write_validated(p, src, tag="v1/attention/backends/mla/indexer.py")


def patch_sparse_mqa_sm80(vllm_root: Path) -> None:
    p = vllm_root / "models/mistral/mistral_large5/nvidia/sparse_mqa.py"
    src = load_orig(p)

    src = replace_once(
        src,
        """    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in (9, 10)""",
        """    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in (8, 9, 10)""",
        tag="sparse_mqa:sm80_cap",
    )

    write_validated(p, src, tag="mistral_large5/nvidia/sparse_mqa.py")


def patch_reasoning_special_tokens(vllm_root: Path) -> None:
    p = vllm_root / "config/reasoning.py"
    src = load_orig(p)

    src = replace_once(
        src,
        """        self._reasoning_start_token_ids = tokenizer.encode(
            reasoning_start_str, add_special_tokens=False
        )
        self._reasoning_end_token_ids = tokenizer.encode(
            reasoning_end_str, add_special_tokens=False
        )
        self._natural_reasoning_end_token_ids = tokenizer.encode(
            natural_reasoning_end_str, add_special_tokens=False
        )""",
        """        def _encode_reasoning_str(text: str) -> list[int]:
            # Mistral Tekkenizer splits `[THINK]`/`[/THINK]` into ASCII pieces
            # in `encode(..., add_special_tokens=False)` instead of emitting
            # special token IDs (34/35). Resolve known special tokens explicitly.
            specials = [
                tok
                for tok in (getattr(tokenizer, "all_special_tokens", None) or [])
                if isinstance(tok, str) and tok and tok in text
            ]
            if not specials:
                return tokenizer.encode(text, add_special_tokens=False)
            import re as _re

            specials.sort(key=len, reverse=True)
            pattern = "(" + "|".join(_re.escape(t) for t in specials) + ")"
            ids: list[int] = []
            for part in _re.split(pattern, text):
                if not part:
                    continue
                if part in specials:
                    tid = tokenizer.convert_tokens_to_ids(part)
                    if isinstance(tid, int) and tid >= 0:
                        ids.append(tid)
                        continue
                ids.extend(tokenizer.encode(part, add_special_tokens=False))
            return ids

        self._reasoning_start_token_ids = _encode_reasoning_str(
            reasoning_start_str
        )
        self._reasoning_end_token_ids = _encode_reasoning_str(
            reasoning_end_str
        )
        self._natural_reasoning_end_token_ids = _encode_reasoning_str(
            natural_reasoning_end_str
        )""",
        tag="config/reasoning.py:special_tokens",
    )

    write_validated(p, src, tag="config/reasoning.py")


def patch_sparse_mqa_fp8_sm80(vllm_root: Path) -> None:
    # 7a. sparse_mqa_fp8_cache.py: bit-exact SM80 software E4M3FN pack
    p_cache = vllm_root / "models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py"
    src = load_orig(p_cache)
    src = replace_once(
        src,
        "from vllm.triton_utils import tl, triton",
        "from vllm.platforms import current_platform\nfrom vllm.triton_utils import tl, triton",
        tag="sparse_mqa_fp8_cache:import",
    )
    src = replace_once(
        src,
        "@triton.jit\ndef _write_fp8_rows_kernel(",
        """@triton.jit
def _f32_to_e4m3fn_u8(x):
    xb = x.to(tl.uint32, bitcast=True)
    sign = (xb >> 24) & 0x80
    ax = xb & 0x7FFFFFFF
    ax_r = ax + 0x0007FFFF + ((ax >> 20) & 1)
    e_out = (ax_r >> 23) - 120
    m_out = (ax_r >> 20) & 0x07
    u_norm = tl.minimum((e_out << 3) | m_out, 0x7E)
    ax_f = tl.abs(x) * 512.0
    u_sub = ((ax_f + 12582912.0).to(tl.uint32, bitcast=True)) & 0x0F
    return (sign | tl.where(ax < 0x3C800000, u_sub, u_norm)).to(tl.uint8)


@triton.jit
def _write_fp8_rows_kernel(""",
        tag="sparse_mqa_fp8_cache:helper",
    )
    src = replace_once(
        src,
        """    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:""",
        """    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    USE_SM80_SW_FP8: tl.constexpr,
) -> None:""",
        tag="sparse_mqa_fp8_cache:sig",
    )
    src = replace_once(
        src,
        """            quant = tl.clamp(x * quant_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )""",
        """            clamped = tl.clamp(x * quant_scale, -448.0, 448.0)
            if USE_SM80_SW_FP8:
                q_u8 = _f32_to_e4m3fn_u8(clamped)
            else:
                q_u8 = clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                q_u8,
            )""",
        tag="sparse_mqa_fp8_cache:body",
    )
    src = replace_once(
        src,
        """        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )""",
        """        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        USE_SM80_SW_FP8=(
            current_platform.is_cuda() and current_platform.is_device_capability(80)
        ),
        num_warps=1,
    )""",
        tag="sparse_mqa_fp8_cache:call",
    )
    write_validated(p_cache, src, tag="sparse_mqa_fp8_cache.py")

    # 7b. sparse_mqa_triton.py: bit-exact SM80 software E4M3FN unpack
    p_triton = vllm_root / "models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py"
    src = load_orig(p_triton)
    src = replace_once(
        src,
        "from vllm.triton_utils import LOG2E, LOGE2, tl, triton",
        "from vllm.platforms import current_platform\nfrom vllm.triton_utils import LOG2E, LOGE2, tl, triton",
        tag="sparse_mqa_triton:import",
    )
    src = replace_once(
        src,
        "@triton.jit\ndef _compute_fp8_tile(",
        """@triton.jit
def _e4m3fn_u8_to_f32(u_u8):
    u = u_u8.to(tl.uint32)
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    f32_norm = (sign | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
    mag_sub = mant.to(tl.float32) * 0.001953125
    f32_sub = tl.where((u & 0x80) != 0, -mag_sub, mag_sub)
    return tl.where(exp == 0, f32_sub, f32_norm)


@triton.jit
def _compute_fp8_tile(""",
        tag="sparse_mqa_triton:helper",
    )
    src = replace_once(
        src,
        """    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:""",
        """    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    USE_SM80_SW_FP8: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:""",
        tag="sparse_mqa_triton:tile_sig",
    )
    src = replace_once(
        src,
        """        k0 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        k1 = tl.load(
            kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],
            mask=mask_kv[None, :],
            other=0.0,
        ).to(q0.dtype)
        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * (
            sm_scale_log2
        )
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)""",
        """        if USE_SM80_SW_FP8:
            k0 = _e4m3fn_u8_to_f32(
                tl.load(
                    kv_u8_ptr + row_offs[None, :] + offs_g[:, None],
                    mask=mask_kv[None, :],
                    other=0,
                )
            ).to(q0.dtype)
            k1 = _e4m3fn_u8_to_f32(
                tl.load(
                    kv_u8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],
                    mask=mask_kv[None, :],
                    other=0,
                )
            ).to(q0.dtype)
        else:
            k0 = tl.load(
                kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],
                mask=mask_kv[None, :],
                other=0.0,
            ).to(q0.dtype)
            k1 = tl.load(
                kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],
                mask=mask_kv[None, :],
                other=0.0,
            ).to(q0.dtype)
        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * (
            sm_scale_log2
        )
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        if USE_SM80_SW_FP8:
            v0 = _e4m3fn_u8_to_f32(
                tl.load(
                    kv_u8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0,
                )
            ).to(q0.dtype)
            v1 = _e4m3fn_u8_to_f32(
                tl.load(
                    kv_u8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0,
                )
            ).to(q0.dtype)
        else:
            v0 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            ).to(q0.dtype)
            v1 = tl.load(
                kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
                mask=mask_kv[:, None],
                other=0.0,
            ).to(q0.dtype)""",
        tag="sparse_mqa_triton:tile_loads",
    )
    src = replace_once(
        src,
        """    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)""",
        """    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
    USE_SM80_SW_FP8: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)""",
        tag="sparse_mqa_triton:final_sig",
    )
    src = replace_once(
        src,
        """        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )""",
        """        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
        USE_SM80_SW_FP8=USE_SM80_SW_FP8,
    )""",
        tag="sparse_mqa_triton:final_call",
    )
    src = replace_once(
        src,
        """    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)""",
        """    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
    USE_SM80_SW_FP8: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)""",
        tag="sparse_mqa_triton:split_sig",
    )
    src = replace_once(
        src,
        """        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)""",
        """        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
        USE_SM80_SW_FP8=USE_SM80_SW_FP8,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)""",
        tag="sparse_mqa_triton:split_call",
    )
    src = replace_once(
        src,
        """    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE: tl.constexpr,
) -> None:""",
        """    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE: tl.constexpr,
    USE_SM80_SW_FP8: tl.constexpr,
) -> None:""",
        tag="sparse_mqa_triton:gather_sig",
    )
    src = replace_once(
        src,
        """        vals = tl.load(
            kv_fp8_ptr + src_off + g * GROUP_SIZE + cols,
            mask=valid,
            other=0.0,
        ).to(tl.float32)""",
        """        if USE_SM80_SW_FP8:
            vals = _e4m3fn_u8_to_f32(
                tl.load(
                    kv_u8_ptr + src_off + g * GROUP_SIZE + cols,
                    mask=valid,
                    other=0,
                )
            )
        else:
            vals = tl.load(
                kv_fp8_ptr + src_off + g * GROUP_SIZE + cols,
                mask=valid,
                other=0.0,
            ).to(tl.float32)""",
        tag="sparse_mqa_triton:gather_body",
    )
    src = replace_once(
        src,
        """        if is_fp8:
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                kv.view(torch.float8_e4m3fn),
                kv,""",
        """        if is_fp8:
            use_sm80_sw_fp8 = (
                current_platform.is_cuda() and current_platform.is_device_capability(80)
            )
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                kv if use_sm80_sw_fp8 else kv.view(torch.float8_e4m3fn),
                kv,""",
        tag="sparse_mqa_triton:launch_final_ptr",
    )
    src = replace_once(
        src,
        """                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        else:""",
        """                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                USE_SM80_SW_FP8=use_sm80_sw_fp8,
                num_warps=num_warps,
                num_stages=2,
            )
        else:""",
        tag="sparse_mqa_triton:launch_final_arg",
    )
    src = replace_once(
        src,
        """    if is_fp8:
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            kv.view(torch.float8_e4m3fn),
            kv,""",
        """    if is_fp8:
        use_sm80_sw_fp8 = (
            current_platform.is_cuda() and current_platform.is_device_capability(80)
        )
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            kv if use_sm80_sw_fp8 else kv.view(torch.float8_e4m3fn),
            kv,""",
        tag="sparse_mqa_triton:launch_split_ptr",
    )
    src = replace_once(
        src,
        """            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )
    else:""",
        """            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            USE_SM80_SW_FP8=use_sm80_sw_fp8,
            num_warps=num_warps,
            num_stages=2,
        )
    else:""",
        tag="sparse_mqa_triton:launch_split_arg",
    )
    src = replace_once(
        src,
        """    _gather_mqa_fp8_rows_kernel[(num_rows,)](
        kv.view(torch.float8_e4m3fn),
        kv,
        kv.stride(0),
        kv.shape[0],
        rows,
        num_rows,
        out,
        out.stride(0),
        GROUP_SIZE=_GROUP_SIZE,
        num_warps=2,
    )""",
        """    use_sm80_sw_fp8 = (
        current_platform.is_cuda() and current_platform.is_device_capability(80)
    )
    _gather_mqa_fp8_rows_kernel[(num_rows,)](
        kv if use_sm80_sw_fp8 else kv.view(torch.float8_e4m3fn),
        kv,
        kv.stride(0),
        kv.shape[0],
        rows,
        num_rows,
        out,
        out.stride(0),
        GROUP_SIZE=_GROUP_SIZE,
        USE_SM80_SW_FP8=use_sm80_sw_fp8,
        num_warps=2,
    )""",
        tag="sparse_mqa_triton:launch_gather",
    )
    write_validated(p_triton, src, tag="sparse_mqa_triton.py")


def patch_model_fitq_skip(vllm_root: Path) -> None:
    """Patch `model.py` so `prepare_ml5_weights` skips checkpoint MXFP4 routed-expert
    tensors for layers handled by `Ml5FitqMoEMethod` (faster boot & clean stock-dir overlay)."""
    p = vllm_root / "models/mistral/mistral_large5/nvidia/model.py"
    src = load_orig(p)

    src = replace_once(
        src,
        """    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():""",
        """    mxfp4_moe_prefixes: set[str] = set()
    fitq_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():""",
        tag="model_fitq:init_set",
    )
    src = replace_once(
        src,
        """        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):""",
        """        elif isinstance(module, RoutedExperts) and (
            type(getattr(module, "quant_method", None)).__name__ == "Ml5FitqMoEMethod"
        ):
            fitq_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                fitq_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):""",
        tag="model_fitq:collect_prefix",
    )
    src = replace_once(
        src,
        """    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears""",
        """    return (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
        fitq_moe_prefixes,
    )""",
        tag="model_fitq:return_tuple",
    )
    src = replace_once(
        src,
        """    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)""",
        """    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
        fitq_moe_prefixes,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)
    fitq_moe_prefix_tuple = tuple(fitq_moe_prefixes)""",
        tag="model_fitq:unpack_tuple",
    )
    src = replace_once(
        src,
        """        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (""",
        """        layer, _, leaf = mapped_name.rpartition(".")
        if bool(fitq_moe_prefix_tuple) and layer.startswith(fitq_moe_prefix_tuple):
            continue
        is_mxfp8_target = layer in mxfp8_linears or (""",
        tag="model_fitq:skip_yield",
    )
    write_validated(p, src, tag="mistral_large5/nvidia/model.py")


def patch_mtp_skip_throwaway_embed_lmhead(vllm_root: Path) -> None:
    """Patch `mtp.py` so `MistralLarge5MTP` skips allocating throwaway
    `VocabParallelEmbedding` and `ParallelLMHead` placeholders (~2.75 GiB/GPU on Flash)
    that `load_eagle_model` immediately replaces with target aliases."""
    p = vllm_root / "models/mistral/mistral_large5/nvidia/mtp.py"
    src = load_orig(p)

    src = replace_once(
        src,
        """        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )""",
        """        # Shared with the target (aliased by `load_eagle_model`);
        # skip throwaway ~1.375 GiB/GPU placeholder allocation during draft init.
        self.embed_tokens: VocabParallelEmbedding | None = None""",
        tag="mtp:skip_embed_tokens",
    )
    src = replace_once(
        src,
        """        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )""",
        """        # Shared with the target (aliased by `load_eagle_model`);
        # skip throwaway ~1.375 GiB/GPU placeholder allocation during draft init.
        self.lm_head: ParallelLMHead | None = None""",
        tag="mtp:skip_lm_head",
    )
    write_validated(p, src, tag="mistral_large5/nvidia/mtp.py")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-vllm-package-dir>", file=sys.stderr)
        sys.exit(2)
    vllm_root = Path(sys.argv[1]).resolve()
    if not (vllm_root / "models/mistral/mistral_large5/nvidia/model.py").is_file():
        print(f"ERROR: Not a Mistral5 vLLM root: {vllm_root}", file=sys.stderr)
        sys.exit(1)
    patch_mxfp4_routed_experts(vllm_root)
    patch_models_config(vllm_root)
    patch_ml5_indexer(vllm_root)
    patch_mla_indexer_metadata(vllm_root)
    patch_sparse_mqa_sm80(vllm_root)
    patch_reasoning_special_tokens(vllm_root)
    patch_sparse_mqa_fp8_sm80(vllm_root)
    patch_model_fitq_skip(vllm_root)
    patch_mtp_skip_throwaway_embed_lmhead(vllm_root)
    print("ALL 10 MISTRAL5 SM80 PATCHES APPLIED CLEANLY.")


if __name__ == "__main__":
    main()
