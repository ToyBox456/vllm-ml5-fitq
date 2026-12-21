#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM80 Marlin W8A16 MXFP8 dense linear method for Mistral Large 5 (`NemoChonk`).

Quantizes eligible dense linear layers (GDP `wqkv_gate`/`o_proj`, DSA `qkv_proj`/`o_proj`,
dense FFN `mlp.w1`/`w2`, `shared_experts.w1`/`w2`, latent `routed_expert_{down,up}_proj`,
and MTP `eagle_linear`) to OCP MXFP8 (float8_e4m3fn + block-32 UE8M0 power-of-two scales)
and repacks them into vLLM's SM80 Marlin W8A16 kernel (`prepare_mxfp8_layer_for_marlin` +
`apply_mxfp8_marlin_linear`).

Strictly preserves in BF16:
  - `embed_tokens`, `lm_head` (`ParallelLMHead`)
  - `vision_encoder`, `vision_language_adapter`, `patch_merger`
  - MoE router `gate`
  - DSA `indexer` (`wq_b`, `wk_weights_proj`)
  - GDP `w_decay_beta`, `conv1d`
  - All norms and 1D parameters

Supports both:
  1. Online BF16 -> MXFP8 quantization during `process_weights_after_loading` (for stock
     BF16 checkpoints like NemoChonk-Nano / NemoChonk-Flash when `VLLM_ML5_SM80_DENSE_FP8=marlin`).
  2. Offline pre-quantized MXFP8 weights (`weight` fp8_e4m3fn + `weight_scale` uint8 UE8M0)
     loaded directly without BF16 peak memory.
"""
from __future__ import annotations

import os
from typing import Any

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_mxfp8_marlin_linear,
    prepare_mxfp8_layer_for_marlin,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

# Strict suffix whitelist of eligible dense LinearBase modules.
_ELIGIBLE_SUFFIXES: tuple[str, ...] = (
    ".self_attn.wqkv_gate",
    ".self_attn.qkv_proj",
    ".self_attn.o_proj",
    ".mlp.w1",
    ".mlp.w2",
    ".shared_experts.w1",
    ".shared_experts.w2",
    ".routed_expert_down_proj",
    ".routed_expert_up_proj",
    ".eagle_linear",
)

_EXCLUDED_SUBSTRS: tuple[str, ...] = (
    "vision_encoder",
    "vision_language_adapter",
    "patch_merger",
    ".indexer.",
    ".conv1d",
    ".w_decay_beta",
    ".gate",
    "lm_head",
    "embed_tokens",
)

_SHARED_MARLIN_WS: dict[int, torch.Tensor] = {}


def sm80_dense_fp8_mode() -> str:
    """Return `marlin` or `bf16` from `VLLM_ML5_SM80_DENSE_FP8` (default `bf16`)."""
    raw = os.environ.get("VLLM_ML5_SM80_DENSE_FP8", "bf16").strip().lower()
    if raw in ("1", "true", "on", "marlin", "mxfp8", "fp8"):
        return "marlin"
    if raw in ("0", "false", "off", "bf16", ""):
        return "bf16"
    raise ValueError(
        f"Invalid VLLM_ML5_SM80_DENSE_FP8={raw!r}; expected 'bf16' or 'marlin'."
    )


def is_eligible_ml5_marlin_dense(layer: torch.nn.Module, prefix: str) -> bool:
    """Check whether `layer` at `prefix` is an eligible dense linear for SM80 Marlin MXFP8."""
    if not isinstance(layer, LinearBase) or isinstance(layer, ParallelLMHead):
        return False
    if not prefix:
        return False
    if any(ex in prefix for ex in _EXCLUDED_SUBSTRS):
        return False
    if not (prefix == "eagle_linear" or prefix.endswith(_ELIGIBLE_SUFFIXES)):
        return False
    # Check Marlin MXFP8 group_size=32 compatibility (ReplicatedLinear uses input_size/output_size)
    k_part = getattr(layer, "input_size_per_partition", None)
    if k_part is None:
        k_part = getattr(layer, "input_size", 0)
    n_part = getattr(layer, "output_size_per_partition", None)
    if n_part is None:
        n_part = getattr(layer, "output_size", 0)
    if k_part <= 0 or n_part <= 0 or (k_part % 32 != 0):
        return False
    return True


def _get_shared_workspace(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    ws = _SHARED_MARLIN_WS.get(idx)
    if ws is None:
        ws = marlin_make_workspace_new(device)
        _SHARED_MARLIN_WS[idx] = ws
    return ws


@torch.no_grad()
def quantize_bf16_to_mxfp8_block32(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] BF16/FP32 weight to OCP MXFP8 (fp8_e4m3fn + uint8 UE8M0, block 32).

    Matches standard power-of-two UE8M0 scaling: scale = 2^ceil(log2(amax / 448.0)).
    """
    assert weight.ndim == 2 and weight.shape[1] % 32 == 0, (
        f"MXFP8 block-32 requires 2D [N, K] with K % 32 == 0, got {tuple(weight.shape)}"
    )
    n, k = weight.shape
    w_f32 = weight.float().view(n, k // 32, 32)
    amax = w_f32.abs().amax(dim=-1)  # [N, K//32]
    # Power-of-two ceil scale (matching sparse_mqa_fp8_cache / OCP MXFP8 UE8M0)
    raw_scale = (amax / 448.0).clamp_min(2.0**-126)
    bits = raw_scale.view(torch.int32)
    # Ceil to next power of 2 in IEEE fp32 exponent
    ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
    exp_u8 = ((ceil_bits >> 23) & 0xFF).to(torch.uint8)
    # Zero blocks get exponent 0 (scale=0 -> quant=0)
    is_zero = amax == 0.0
    exp_u8 = torch.where(is_zero, torch.zeros_like(exp_u8), exp_u8)
    pow2_scale = ceil_bits.view(torch.float32)
    inv_scale = torch.where(is_zero, torch.zeros_like(pow2_scale), 1.0 / pow2_scale)
    q = (w_f32 * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(n, k).contiguous(), exp_u8.contiguous()


class MistralSm80OnlineMarlinMxFp8LinearMethod(UnquantizedLinearMethod):
    """SM80 Marlin W8A16 MXFP8 linear method with online BF16 -> MXFP8 quantization.

    Subclasses `UnquantizedLinearMethod` so `prepare_ml5_weights()` classifies
    the layer under `bf16_linears` (loading stock BF16 weights and skipping any
    unused `qscale_weight` tensors), then quantizes to OCP MXFP8 block-32 and
    repacks to Marlin W8A16 in `process_weights_after_loading`.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "input_size_per_partition"):
            layer.input_size_per_partition = int(layer.input_size)
        if not hasattr(layer, "output_size_per_partition"):
            layer.output_size_per_partition = int(layer.output_size)
        q_w, q_s = quantize_bf16_to_mxfp8_block32(layer.weight.data)
        layer.weight = Parameter(q_w, requires_grad=False)
        layer.weight_scale = Parameter(q_s, requires_grad=False)
        prepare_mxfp8_layer_for_marlin(layer)
        _get_shared_workspace(layer.weight.device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_mxfp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=_get_shared_workspace(layer.weight.device),
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


class MistralSm80OfflineMarlinMxFp8LinearMethod(LinearMethodBase):
    """SM80 Marlin W8A16 MXFP8 linear method loading pre-quantized MXFP8 weights."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        layer.output_size_per_partition = output_size_per_partition
        layer.input_size_per_partition = input_size_per_partition

        weight_loader = extra_weight_attrs.get("weight_loader")
        weight = Parameter(
            torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            weight,
            {
                "input_dim": 1,
                "output_dim": 0,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("weight", weight)

        scale = Parameter(
            torch.empty(
                output_size_per_partition,
                input_size_per_partition // 32,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            scale,
            {
                "input_dim": 1,
                "output_dim": 0,
                "weight_loader": weight_loader,
            },
        )
        layer.register_parameter("weight_scale", scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(layer, "input_size_per_partition"):
            layer.input_size_per_partition = int(layer.input_size)
        if not hasattr(layer, "output_size_per_partition"):
            layer.output_size_per_partition = int(layer.output_size)
        prepare_mxfp8_layer_for_marlin(layer)
        _get_shared_workspace(layer.weight.device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_mxfp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=_get_shared_workspace(layer.weight.device),
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


# Backwards-compatible alias
MistralSm80MarlinMxFp8LinearMethod = MistralSm80OnlineMarlinMxFp8LinearMethod


def maybe_get_sm80_dense_quant_method(
    layer: torch.nn.Module, prefix: str, *, offline_mxfp8: bool = False
) -> LinearMethodBase | None:
    """Return an SM80 Marlin MXFP8 linear method if enabled and eligible, else None."""
    if not (current_platform.is_cuda() and current_platform.is_device_capability(80)):
        return None
    if not offline_mxfp8 and sm80_dense_fp8_mode() != "marlin":
        return None
    if is_eligible_ml5_marlin_dense(layer, prefix):
        return (
            MistralSm80OfflineMarlinMxFp8LinearMethod()
            if offline_mxfp8
            else MistralSm80OnlineMarlinMxFp8LinearMethod()
        )
    return UnquantizedLinearMethod()
