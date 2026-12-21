#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Native FITQ 1.0 (t3) 2-matrix Clamped-ReLU^2 + Per-Expert Variable-Width (I_e)
MoE method for Mistral Large 5 (`NemoChonk-Nano` & `NemoChonk-Flash`) on SM80.

Features:
  - Single fused CUDA kernel `_fitq_C.fitq_moe_relu2_fused` (INT8 A8 TC, zero host-sync,
    CUDA-Graph bit-exact, shared GPU workspace reused across all MoE layers).
  - True per-expert variable intermediate width `I_e` (e.g. lossless `w2==0` dead-neuron
    removal aligned to `tp_size * rot_mid`), skipping dead tiles in both Stage 0 and Stage 1.
  - Exact TP=1/2/4 sharding via 16x16 tile slicing (`I_loc = I_e // tp_size`, divisible by
    `rot_w1_out` and `rot_w2_in`).
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger(__name__)

_FITQ_CODE_SPEC: dict[str, tuple[int, int]] = {
    "t2": (16, 32347),
    "t2p5": (20, 32347),
    "t3": (24, 32347),
    "t3p5": (28, 5376),
    "t4": (32, 7296),
    "t5": (40, 29312),
    "t6": (48, 28800),
}

_FITQ_OPS = None
_MANIFEST_CACHE: dict[str, dict[str, Any]] = {}
_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}


def _load_fitq_ops():
    global _FITQ_OPS
    if _FITQ_OPS is not None:
        return _FITQ_OPS

    candidates: list[Path] = []
    env_so = os.environ.get("VLLM_ML5_FITQ_EXT", "").strip()
    if env_so:
        candidates.append(Path(env_so))
    candidates.append(Path(__file__).resolve().with_name("_fitq_C.so"))

    so_path = next((p for p in candidates if p.is_file()), None)
    if so_path is None:
        raise FileNotFoundError(
            "ML5 FITQ CUDA extension _fitq_C.so not found; checked: "
            + ", ".join(str(p) for p in candidates)
        )
    spec = importlib.util.spec_from_file_location("_fitq_C", str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ops = torch.ops._fitq_C
    if not hasattr(ops, "fitq_moe_relu2_fused"):
        raise RuntimeError(
            f"Loaded {so_path}, but it lacks fitq_moe_relu2_fused (needs patch_fitq_csrc_relu2.py build)."
        )
    _FITQ_OPS = ops
    logger.info_once("Loaded ML5 FITQ ReLU^2 CUDA extension from %s", so_path)
    return _FITQ_OPS


def _get_manifest(manifest_path: Path) -> dict[str, Any]:
    key = str(manifest_path.resolve())
    m = _MANIFEST_CACHE.get(key)
    if m is None:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        _MANIFEST_CACHE[key] = m
    return m


def _get_shared_workspace(
    device: torch.device,
    max_rows: int,
    hidden_size: int,
    max_intermediate_size: int,
    topk: int,
    local_experts: int,
) -> tuple[torch.Tensor, int]:
    fitq_ops = _load_fitq_ops()
    req_words = int(
        fitq_ops.fitq_moe_relu2_workspace_size(
            max_rows, hidden_size, max_intermediate_size, topk, local_experts
        )
    )
    key = (device.type, device.index if device.index is not None else 0)
    prev = _SHARED_WS.get(key)
    if prev is not None and prev[0].numel() >= req_words:
        return prev[0], max_rows if prev[1] >= max_rows else prev[1]
    ws = torch.empty((req_words,), dtype=torch.int32, device=device)
    _SHARED_WS[key] = (ws, max_rows)
    return ws, max_rows


def _align16(n: int) -> int:
    return (n + 15) // 16 * 16


def _extract_sign_slice(words_u32: np.ndarray, start: int, stop: int) -> np.ndarray:
    assert start % 32 == 0 and stop % 32 == 0
    return np.ascontiguousarray(words_u32[start // 32 : stop // 32].view(np.int32))


def _load_ml5_fitq_layer_for_tp(
    manifest_path: Path,
    layer_key: str,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Load one ML5 variable-width FITQ layer from `layer_XX.bin` into a contiguous GPU pool."""
    t0 = time.perf_counter()
    fitq_ops = _load_fitq_ops()
    manifest = _get_manifest(manifest_path)
    l_meta = manifest["layers"][layer_key]
    fitq_dir = manifest_path.parent
    bin_path = fitq_dir / l_meta["file"]

    D = int(hidden_size)
    n_experts = int(l_meta["n_experts"])
    shared_w1_rot_in = int(l_meta["shared_w1_rot_in"])

    raw_chunks: list[bytes] = []
    offsets: list[list[list[int]]] = []
    meta_host = np.zeros((n_experts, 2, 6), dtype=np.int64)
    units_host = np.zeros((n_experts, 2), dtype=np.float32)
    cur_off = 0

    def push_bytes(b: bytes) -> int:
        nonlocal cur_off
        pad = _align16(cur_off) - cur_off
        if pad:
            raw_chunks.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        raw_chunks.append(b)
        cur_off += len(b)
        return off

    w1_cids: set[int] = set()
    w2_cids: set[int] = set()
    max_I_loc = 0

    def _resolve_bin(name: str) -> Path:
        p = Path(name)
        return p if p.is_absolute() else (fitq_dir / p)

    open_files: dict[Path, Any] = {}

    def _get_fp(name: str):
        p = _resolve_bin(name)
        fp = open_files.get(p)
        if fp is None:
            fp = open(p, "rb")
            open_files[p] = fp
        return fp

    try:
        # Shared w1 sign_in [D//32] uint32
        f_shared = _get_fp(l_meta["file"])
        f_shared.seek(int(l_meta["shared_w1_sign_in_off"]))
        shared_sign_u32 = np.frombuffer(f_shared.read((D // 32) * 4), dtype=np.uint32).copy()
        shared_w1_sign = torch.from_numpy(shared_sign_u32.view(np.int32)).to(device=device)

        for e_idx, erec in enumerate(l_meta["experts"]):
            assert int(erec["e"]) == e_idx
            f = _get_fp(erec.get("file") or l_meta["file"])
            I_full = int(erec["I"])
            assert I_full % tp_size == 0, f"{layer_key} e={e_idx}: I={I_full} not divisible by tp={tp_size}"
            I_loc = I_full // tp_size
            rot_w1_out = int(erec["rot_w1_out"])
            rot_w2_in = int(erec["rot_w2_in"])
            rot_w2_out = int(erec["rot_w2_out"])
            if tp_size > 1:
                assert I_loc % rot_w1_out == 0 and I_loc % rot_w2_in == 0, (
                    f"{layer_key} e={e_idx}: I_loc={I_loc} not divisible by rot ({rot_w1_out}/{rot_w2_in})"
                )
            assert I_loc % 16 == 0
            if I_loc > max_I_loc:
                max_I_loc = I_loc

            w1_code = str(erec["w1_code"])
            w2_code = str(erec["w2_code"])
            w1_w, w1_c256 = _FITQ_CODE_SPEC[w1_code]
            w2_w, w2_c256 = _FITQ_CODE_SPEC[w2_code]
            w1_cid = int(fitq_ops.fitq_code_id(w1_code))
            w2_cid = int(fitq_ops.fitq_code_id(w2_code))
            w1_cids.add(w1_cid)
            w2_cids.add(w2_cid)

            i0 = tp_rank * I_loc
            i1 = i0 + I_loc

            # Stage 0: w1 [I_full/16, D/16, w1_w] uint32 -> slice rows [i0/16 : i1/16]
            row_tile_bytes = (D // 16) * w1_w * 4
            f.seek(int(erec["w1_off"]) + (i0 // 16) * row_tile_bytes)
            w1_bytes = f.read((I_loc // 16) * row_tile_bytes)

            f.seek(int(erec["w1_srow_off"]) + i0 * 2)
            w1_srow_bytes = f.read(I_loc * 2)

            f.seek(int(erec["w1_osign_off"]))
            w1_osign_full = np.frombuffer(f.read((I_full // 32) * 4), dtype=np.uint32)
            w1_osign_bytes = _extract_sign_slice(w1_osign_full, i0, i1).tobytes()

            # Stage 1: w2 [D/16, I_full/16, w2_w] uint32 -> slice cols [:, i0/16 : i1/16, :]
            if tp_size == 1:
                f.seek(int(erec["w2_off"]))
                w2_bytes = f.read((D // 16) * (I_full // 16) * w2_w * 4)
            else:
                f.seek(int(erec["w2_off"]))
                w2_full = np.frombuffer(
                    f.read((D // 16) * (I_full // 16) * w2_w * 4), dtype=np.uint32
                ).reshape(D // 16, I_full // 16, w2_w)
                w2_bytes = np.ascontiguousarray(w2_full[:, i0 // 16 : i1 // 16, :]).tobytes()

            f.seek(int(erec["w2_srow_off"]))
            w2_srow_bytes = f.read(D * 2)

            f.seek(int(erec["w2_isign_off"]))
            w2_isign_full = np.frombuffer(f.read((I_full // 32) * 4), dtype=np.uint32)
            w2_isign_bytes = _extract_sign_slice(w2_isign_full, i0, i1).tobytes()

            f.seek(int(erec["w2_osign_off"]))
            w2_osign_bytes = f.read((D // 32) * 4)

            o_w1 = push_bytes(w1_bytes)
            o_w1_sr = push_bytes(w1_srow_bytes)
            o_w1_os = push_bytes(w1_osign_bytes)
            o_w2 = push_bytes(w2_bytes)
            o_w2_sr = push_bytes(w2_srow_bytes)
            o_w2_is = push_bytes(w2_isign_bytes)
            o_w2_os = push_bytes(w2_osign_bytes)

            offsets.append([
                [o_w1, o_w1_sr, -1, o_w1_os],
                [o_w2, o_w2_sr, o_w2_is, o_w2_os],
            ])
            meta_host[e_idx, 0] = [w1_cid, D, I_loc, shared_w1_rot_in, rot_w1_out, w1_c256]
            meta_host[e_idx, 1] = [w2_cid, I_loc, D, rot_w2_in, rot_w2_out, w2_c256]
            units_host[e_idx, 0] = float(erec["w1_unit"])
            units_host[e_idx, 1] = float(erec["w2_unit"])
    finally:
        for fp in open_files.values():
            fp.close()

    pool_cpu = torch.frombuffer(bytearray(b"".join(raw_chunks)), dtype=torch.uint8)
    pool_gpu = pool_cpu.to(device=device, non_blocking=False)
    base_ptr = int(pool_gpu.data_ptr())

    ptrs_host = np.zeros((n_experts, 2, 4), dtype=np.int64)
    for e_idx in range(n_experts):
        for st in range(2):
            for k in range(4):
                off = offsets[e_idx][st][k]
                ptrs_host[e_idx, st, k] = 0 if off < 0 else (base_ptr + off)

    ptrs_gpu = torch.from_numpy(ptrs_host).to(device=device)
    meta_gpu = torch.from_numpy(meta_host).to(device=device)
    units_gpu = torch.from_numpy(units_host).to(device=device)
    emap_gpu = torch.arange(n_experts, dtype=torch.int32, device=device)

    dt = time.perf_counter() - t0
    logger.info(
        "ML5 FITQ loaded %s (tp=%d/%d, E=%d, max_I_loc=%d, pool=%.2f MiB) in %.2fs",
        layer_key, tp_rank, tp_size, n_experts, max_I_loc, pool_gpu.numel() / 1024**2, dt,
    )
    return {
        "pool": pool_gpu,
        "shared_w1_sign": shared_w1_sign,
        "ptrs": ptrs_gpu,
        "meta": meta_gpu,
        "units": units_gpu,
        "expert_map": emap_gpu,
        "shared_w1_rot_in": shared_w1_rot_in,
        "max_I_loc": max_I_loc,
        "n_experts": n_experts,
        "w1_code_id": next(iter(w1_cids)) if len(w1_cids) == 1 else -1,
        "w2_code_id": next(iter(w2_cids)) if len(w2_cids) == 1 else -1,
    }


class Ml5FitqMoEMethod(FusedMoEMethodBase):
    """Pure FITQ 2-matrix Clamped-ReLU^2 variable-width MoE method for Mistral Large 5."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        layer_key: str,
        manifest_path: Path,
        clamp_scale: float = 16.0,
    ) -> None:
        super().__init__(moe)
        self.layer_key = layer_key
        self.manifest_path = manifest_path
        self.clamp_scale = float(clamp_scale)
        self.hidden_size = int(getattr(moe, "hidden_dim", getattr(moe, "hidden_size", 0)))
        self.max_I_loc = int(getattr(moe, "intermediate_size_per_partition", 0))
        self.shared_w1_rot_in = 128
        self.w1_code_id = -1
        self.w2_code_id = -1
        self._ws: torch.Tensor | None = None
        self._ws_max_rows = 0

        vllm_cfg = get_current_vllm_config()
        ws_cap = int(os.environ.get("VLLM_ML5_FITQ_WS_MAX_ROWS", "2048"))
        self._max_num_batched_tokens = max(
            min(int(vllm_cfg.scheduler_config.max_num_batched_tokens or 2048), ws_cap),
            256,
        )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.max_I_loc = int(intermediate_size_per_partition)
        # Register dummy zero-size params with a no-op loader so vLLM weight loading
        # cleanly ignores any leftover MXFP4 routed expert tensors if present.
        def _noop_loader(param, loaded_weight, *args, **kwargs):
            return

        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            p = torch.nn.Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
            p.weight_loader = _noop_loader  # type: ignore[attr-defined]
            layer.register_parameter(name, p)

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig | None:
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        packed = _load_ml5_fitq_layer_for_tp(
            manifest_path=self.manifest_path,
            layer_key=self.layer_key,
            tp_rank=tp_rank,
            tp_size=tp_size,
            hidden_size=self.hidden_size,
            device=device,
        )
        layer.register_buffer("fitq_expert_pool", packed["pool"], persistent=False)
        layer.register_buffer("fitq_shared_w1_sign", packed["shared_w1_sign"], persistent=False)
        layer.register_buffer("fitq_expert_ptrs", packed["ptrs"], persistent=False)
        layer.register_buffer("fitq_expert_meta", packed["meta"], persistent=False)
        layer.register_buffer("fitq_expert_units", packed["units"], persistent=False)
        layer.register_buffer("fitq_expert_map", packed["expert_map"], persistent=False)

        self.shared_w1_rot_in = int(packed["shared_w1_rot_in"])
        self.max_I_loc = int(packed["max_I_loc"])
        self.w1_code_id = int(packed["w1_code_id"])
        self.w2_code_id = int(packed["w2_code_id"])

        ws, ws_rows = _get_shared_workspace(
            device=device,
            max_rows=self._max_num_batched_tokens,
            hidden_size=self.hidden_size,
            max_intermediate_size=self.max_I_loc,
            topk=int(layer.top_k),
            local_experts=int(packed["n_experts"]),
        )
        self._ws = ws
        self._ws_max_rows = ws_rows

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        M = x.shape[0]
        if M == 0:
            return torch.empty_like(x)
        fitq_ops = _load_fitq_ops()
        x_bf = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        w_f = (
            topk_weights
            if (topk_weights.dtype in (torch.float32, torch.bfloat16) and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        out = torch.empty_like(x_bf)
        assert self._ws is not None
        if M <= self._ws_max_rows:
            fitq_ops.fitq_moe_relu2_fused(
                x_bf,
                ids_i32,
                w_f,
                layer.fitq_expert_ptrs,
                layer.fitq_expert_meta,
                layer.fitq_expert_units,
                layer.fitq_expert_map,
                layer.fitq_shared_w1_sign,
                self.shared_w1_rot_in,
                self.max_I_loc,
                self.clamp_scale,
                out,
                self._ws,
                self.w1_code_id,
                self.w2_code_id,
            )
            return out

        step = self._ws_max_rows
        for s0 in range(0, M, step):
            s1 = min(M, s0 + step)
            fitq_ops.fitq_moe_relu2_fused(
                x_bf[s0:s1],
                ids_i32[s0:s1],
                w_f[s0:s1],
                layer.fitq_expert_ptrs,
                layer.fitq_expert_meta,
                layer.fitq_expert_units,
                layer.fitq_expert_map,
                layer.fitq_shared_w1_sign,
                self.shared_w1_rot_in,
                self.max_I_loc,
                self.clamp_scale,
                out[s0:s1],
                self._ws,
                self.w1_code_id,
                self.w2_code_id,
            )
        return out


def _resolve_fitq_manifest_from_vllm_config() -> Path | None:
    env_dir = os.environ.get("VLLM_ML5_FITQ_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        m = p / "manifest.json" if p.is_dir() else p
        if m.is_file():
            return m
    try:
        vllm_cfg = get_current_vllm_config()
        model_path = Path(vllm_cfg.model_config.model)
        m = model_path / "fitq_t3" / "manifest.json"
        if m.is_file():
            return m
    except Exception:
        pass
    return None


def _prefix_to_layer_key(prefix: str, manifest: dict[str, Any]) -> str | None:
    """Map vLLM module prefix (e.g. `language_model.model.layers.3.mlp.experts.routed_experts`
    or `model.layers.40.mlp.experts.routed_experts` for MTP) to a key in `manifest['layers']`."""
    layers = manifest.get("layers", {})
    if prefix in layers:
        return prefix
    # Check `.layers.<block_id>.`
    if ".layers." in prefix:
        after = prefix.split(".layers.", 1)[1]
        bid = after.split(".", 1)[0]
        if bid in layers:
            return bid
        if f"layers.{bid}" in layers:
            return f"layers.{bid}"
        # MTP layer: in vLLM MistralLarge5MTP, layer_offset == num_hidden_layers (e.g. 40 for Nano, 52 for Flash)
        if "mtp" in layers and int(bid) >= int(manifest.get("num_backbone_blocks", 40)):
            return "mtp"
    return None


def maybe_ml5_fitq_moe_method(
    moe: FusedMoEConfig, prefix: str
) -> FusedMoEMethodBase | None:
    """Return `Ml5FitqMoEMethod` if a FITQ manifest covers this ML5 MoE layer, else None."""
    manifest_path = _resolve_fitq_manifest_from_vllm_config()
    if manifest_path is None:
        return None
    manifest = _get_manifest(manifest_path)
    lkey = _prefix_to_layer_key(prefix, manifest)
    if lkey is None:
        return None
    clamp_scale = float(manifest.get("clamp_scale", 16.0))
    return Ml5FitqMoEMethod(
        moe=moe,
        layer_key=lkey,
        manifest_path=manifest_path,
        clamp_scale=clamp_scale,
    )
