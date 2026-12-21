#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (`NemoChonk-Nano` & `NemoChonk-Flash`) Variable-Width FITQ Encoder.

Subcommands:
  1. `capture`: Run stock BF16+MXFP4 ML5 through `vllm_ml5` on a calibration corpus
     (default: `fitq/text/default_calib.jsonl.gz`) and save per-MoE-layer latent inputs
     `(x_bf16 [N_tok, D], topk_ids_i16 [N_tok, topk], topk_weights_fp16 [N_tok, topk])`
     plus optional MTP `mtp_layers.0` activations.
  2. `encode`: Resumable per-layer lossless dead-neuron (`w2 == 0` / `w1 == 0`) variable-width
     `I_e` slicing + sequential FITQ (`t3` default) quantization using `Morrowmake/fitq`
     (`round_items` with native multi-host LAN offload via `FITQ_REMOTE_CONF`).
     Writes `layer_<lkey>.bin` + `layer_<lkey>.meta.json` + consolidated `manifest.json`
     consumed directly by `ml5_fitq_moe.py` and `_fitq_C.fitq_moe_relu2_fused`.
  3. `verify-layer`: Load an encoded `layer_<lkey>.bin` through `ml5_fitq_moe` (both TP=1
     and TP=2!) and verify GPU `_fitq_C.fitq_moe_relu2_fused` matches FP32 dequantized
     reference and check proxy quantization error against original MXFP4 weights.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


# ---------------------------------------------------------------------------
# Model discovery (dynamic from params.json + consolidated.safetensors.index)
# ---------------------------------------------------------------------------

def discover_ml5_moe_layers(model_dir: Path) -> dict[str, Any]:
    """Discover all trunk MoE layers + optional MTP MoE layer from `params.json` and index."""
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    from vllm.models.mistral.common.layer_pattern import (
        blocks_of_sublayers,
        parse_hybrid_layer_pattern,
    )

    pat = params["hybrid_layer_pattern"]
    mixers, ffns = parse_hybrid_layer_pattern(pat)
    bmap = blocks_of_sublayers(pat)
    num_backbone_blocks = len(mixers)

    ck_indices = sorted(
        {
            int(k.split(".")[1])
            for k in wm
            if k.startswith("layers.") and ".experts." in k
        }
    )
    layers: list[dict[str, Any]] = []
    for ck in ck_indices:
        blk = int(bmap[ck])
        assert ffns[blk] == "moe", f"Checkpoint layers.{ck} mapped to non-MoE block {blk} ({ffns[blk]})"
        layers.append(
            {
                "lkey": str(blk),
                "blk": blk,
                "ck_prefix": f"layers.{ck}",
                "is_mtp": False,
            }
        )

    has_mtp_moe = any(k.startswith("mtp_layers.0.experts.") for k in wm)
    if has_mtp_moe:
        layers.append(
            {
                "lkey": "mtp",
                "blk": num_backbone_blocks,
                "ck_prefix": "mtp_layers.0",
                "is_mtp": True,
            }
        )

    moe_cfg = params["moe"]
    return {
        "params": params,
        "weight_map": wm,
        "num_backbone_blocks": num_backbone_blocks,
        "hidden_size": int(moe_cfg["expert_latent_dim"]),
        "intermediate_size": int(moe_cfg["expert_hidden_dim"]),
        "num_experts": int(moe_cfg["num_experts"]),
        "topk": int(moe_cfg["num_experts_per_tok"]),
        "clamp_scale": float(params.get("squared_relu_tanh_clamp_scale", 16.0)),
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Fast GPU MXFP4 dequantizer (OCP E2M1 + UE8M0 block-32)
# ---------------------------------------------------------------------------

_FP4_LUT_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class SafetensorPool:
    """Lazy open cache for safetensor shards."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str]):
        self.model_dir = model_dir
        self.weight_map = weight_map
        self._handles: dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        sf = self.weight_map[key]
        h = self._handles.get(sf)
        if h is None:
            h = safe_open(str(self.model_dir / sf), framework="pt", device="cpu")
            self._handles[sf] = h
        return h.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


@torch.no_grad()
def dequant_mxfp4_matrix(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    device: torch.device,
    lut_dev: torch.Tensor,
) -> torch.Tensor:
    """Dequantize packed MXFP4 `w_u8 [M, K//2]` + `s_u8 [M, K//32]` -> FP32 `[M, K]` on `device`."""
    w = w_u8.to(device=device, non_blocking=True)
    s = s_u8.to(device=device, non_blocking=True)
    M, Kh = w.shape
    lo = (w & 0x0F).to(torch.long)
    hi = ((w >> 4) & 0x0F).to(torch.long)
    out = torch.empty((M, Kh * 2), dtype=torch.float32, device=device)
    out[:, 0::2] = lut_dev[lo]
    out[:, 1::2] = lut_dev[hi]
    # OCP UE8M0: scale = 2^(exp - 127); exp == 0 -> 2^-127 (handled by exp2)
    sc = torch.exp2(s.to(torch.float32) - 127.0)
    out.view(M, Kh * 2 // 32, 32).mul_(sc.unsqueeze(-1))
    return out


# ---------------------------------------------------------------------------
# Lossless variable-width slicing + balanced Hadamard-block interleaving
# ---------------------------------------------------------------------------

def slice_and_interleave_live_neurons(
    W1: torch.Tensor,
    W2: torch.Tensor,
    *,
    align: int,
    rot_mid: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Remove 100% dead neurons (`W2[:, j] == 0` or `W1[j, :] == 0`), align `I_e` up to
    `align` (`tp_div * rot_mid`), and distribute live neurons evenly across `rot_mid`-sized
    Hadamard blocks so:
      1. Mathematical pruning error is identically 0.000000.
      2. No `rot_mid` Hadamard block is ever all-zero (avoids RMS=0 scale errors).
      3. TP shards (`[0:I_e/tp]`, `[I_e/tp:2*I_e/tp]`, ...) receive equal live neuron counts.
    """
    I_full, D = W1.shape
    assert W2.shape == (D, I_full)
    live_mask = (W2.abs().amax(dim=0) > 0.0) & (W1.abs().amax(dim=1) > 0.0)
    live_idx = torch.nonzero(live_mask, as_tuple=False).reshape(-1)
    n_live = int(live_idx.numel())

    if n_live == 0:
        # Degenerate all-dead expert: keep first `align` rows/cols (W2 == 0 -> output 0).
        return W1[:align].contiguous(), W2[:, :align].contiguous(), align, 0

    I_e = min(I_full, max(align, ((n_live + align - 1) // align) * align))
    if I_e == I_full:
        return W1.contiguous(), W2.contiguous(), I_full, n_live

    n_blocks = I_e // rot_mid
    assert I_e % rot_mid == 0 and n_blocks >= 1
    # Round-robin place live neuron k into block (k % n_blocks), slot (k // n_blocks)
    k = torch.arange(n_live, device=W1.device, dtype=torch.long)
    dst = (k % n_blocks) * rot_mid + (k // n_blocks)

    W1_new = torch.zeros((I_e, D), dtype=W1.dtype, device=W1.device)
    W2_new = torch.zeros((D, I_e), dtype=W2.dtype, device=W2.device)
    W1_new.index_copy_(0, dst, W1.index_select(0, live_idx))
    W2_new.index_copy_(1, dst, W2.index_select(1, live_idx))
    return W1_new, W2_new, I_e, n_live


# ---------------------------------------------------------------------------
# Calibration text rendering & Subcommand 1: capture
# ---------------------------------------------------------------------------

def _render_record_text(rec: dict[str, Any]) -> str:
    """Render a FITQ jsonl record (`messages` or `text`) into plain calibration text."""
    if "text" in rec and isinstance(rec["text"], str):
        return rec["text"]
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return ""
    parts: list[str] = []
    tools = rec.get("tools")
    if tools:
        try:
            parts.append("[AVAILABLE_TOOLS]" + json.dumps(tools, ensure_ascii=False) + "[/AVAILABLE_TOOLS]")
        except Exception:
            pass
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                c.get("text", "") if isinstance(c, dict) else str(c) for c in content
            )
        reasoning = m.get("reasoning_content") or m.get("thinking") or ""
        tcalls = m.get("tool_calls")
        seg = f"<{role}>\n"
        if reasoning:
            seg += f"[THINK]{reasoning}[/THINK]\n"
        if content:
            seg += str(content)
        if tcalls:
            try:
                seg += "\n[TOOL_CALLS]" + json.dumps(tcalls, ensure_ascii=False)
            except Exception:
                pass
        parts.append(seg)
    return "\n\n".join(parts)


def build_calib_token_chunks(
    model_dir: Path,
    calib_path: Path,
    n_tokens: int,
    seq_len: int,
    seed: int = 0,
) -> list[list[int]]:
    """Tokenize `calib_path` (.jsonl or .jsonl.gz) with MistralTokenizer into fixed `seq_len` chunks."""
    from vllm.tokenizers import get_tokenizer

    tok = get_tokenizer(str(model_dir), tokenizer_mode="mistral")
    opener = gzip.open if str(calib_path).endswith(".gz") else open
    records: list[dict[str, Any]] = []
    with opener(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))

    chunks: list[list[int]] = []
    buf: list[int] = []
    need_chunks = (n_tokens + seq_len - 1) // seq_len
    eos_id = getattr(tok, "eos_token_id", 2) or 2

    for idx in order:
        txt = _render_record_text(records[int(idx)])
        if not txt.strip():
            continue
        ids = tok.encode(txt)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(int(eos_id))
        while len(buf) >= seq_len and len(chunks) < need_chunks:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= need_chunks:
            break

    assert len(chunks) > 0, f"No calibration token chunks built from {calib_path}"
    print(f"[capture] Built {len(chunks)} chunks x {seq_len} = {len(chunks)*seq_len:,} tokens from {calib_path}")
    return chunks


def cmd_capture(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir).resolve()
    calib_path = Path(args.calib_file).resolve()
    out_dir = Path(args.calib_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = discover_ml5_moe_layers(model_dir)
    print(
        f"[capture] Model={model_dir.name} | D_latent={info['hidden_size']} "
        f"I={info['intermediate_size']} E={info['num_experts']} topk={info['topk']} "
        f"MoE_layers={len(info['layers'])}"
    )

    chunks = build_calib_token_chunks(
        model_dir, calib_path, n_tokens=args.n_tokens, seq_len=args.seq_len, seed=args.seed
    )
    total_target_tokens = len(chunks) * args.seq_len

    # Run EngineCore in-process so hooks can directly accumulate activations without ZMQ IPC.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_ML5_SM80_DENSE_FP8", args.dense_fp8)

    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    spec_cfg = None
    if args.capture_mtp:
        spec_cfg = {"method": "mistral_large5_mtp", "num_speculative_tokens": 1}

    llm = LLM(
        model=str(model_dir),
        tokenizer_mode="mistral",
        tensor_parallel_size=args.tp,
        enforce_eager=True,
        language_model_only=True,
        max_model_len=args.seq_len + 64,
        max_num_seqs=args.batch_seqs,
        max_num_batched_tokens=args.seq_len * args.batch_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        speculative_config=spec_cfg,
        trust_remote_code=True,
    )

    # Storage buffers on CPU pinned/paged RAM (pre-allocated or list-accumulated per layer)
    # Using lists of CPU tensors and concatenating once at the end.
    captured: dict[str, dict[str, list[torch.Tensor]]] = {}
    capturing_flag = {"on": False}
    num_backbone_blocks = info["num_backbone_blocks"]

    def _layer_key_from_mod_name(mod_name: str) -> str | None:
        if ".layers." not in mod_name:
            return None
        bid = int(mod_name.split(".layers.", 1)[1].split(".", 1)[0])
        if bid >= num_backbone_blocks:
            return "mtp"
        return str(bid)

    def _install_hooks(model: torch.nn.Module) -> int:
        count = 0
        for name, mod in model.named_modules():
            if isinstance(mod, RoutedExperts) and getattr(mod, "quant_method", None) is not None:
                lkey = _layer_key_from_mod_name(name)
                if lkey is None:
                    continue
                captured[lkey] = {"x": [], "ids": [], "w": []}
                qm = mod.quant_method
                orig_apply = qm.apply

                def _make_wrapper(lk: str, fn):
                    def _wrapped(layer, x, topk_weights, topk_ids, *a, **kw):
                        if capturing_flag["on"] and x.shape[0] > 0:
                            rec = captured[lk]
                            rec["x"].append(x.detach().to(torch.bfloat16).cpu())
                            rec["ids"].append(topk_ids.detach().to(torch.int16).cpu())
                            rec["w"].append(topk_weights.detach().to(torch.float16).cpu())
                        return fn(layer, x, topk_weights, topk_ids, *a, **kw)
                    return _wrapped

                qm.apply = _make_wrapper(lkey, orig_apply)
                count += 1
        return count

    n_hooked = llm.apply_model(_install_hooks)
    print(f"[capture] Installed RoutedExperts capture hooks on {n_hooked} layers: {sorted(captured.keys())}")

    # Hook MTP speculator model too when --capture-mtp is enabled
    if args.capture_mtp:
        def _hook_speculator(worker) -> int:
            spec = getattr(getattr(worker, "model_runner", None), "speculator", None)
            m = getattr(spec, "model", None)
            return _install_hooks(m) if m is not None else 0
        n_mtp = llm.collective_rpc(_hook_speculator)
        print(f"[capture] Installed MTP speculator capture hooks: {n_mtp}")
    # Run prefill batches (max_tokens=1 -> each chunk runs all `seq_len` tokens through trunk)
    t0 = time.perf_counter()
    capturing_flag["on"] = True
    sp = SamplingParams(temperature=0.0, max_tokens=1)
    prompts = [{"prompt_token_ids": c} for c in chunks]
    bs = args.batch_seqs
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        llm.generate(batch, sp, use_tqdm=False)
        done_toks = min((i + bs) * args.seq_len, total_target_tokens)
        dt = time.perf_counter() - t0
        print(
            f"[capture] {done_toks:,}/{total_target_tokens:,} tokens "
            f"({done_toks / max(dt, 1e-3):,.0f} tok/s, elapsed={dt:.1f}s)",
            flush=True,
        )
    capturing_flag["on"] = False

    # Save each captured layer to disk
    summary: dict[str, Any] = {
        "model_dir": str(model_dir),
        "calib_file": str(calib_path),
        "seq_len": args.seq_len,
        "num_chunks": len(chunks),
        "layers": {},
    }
    for lkey, rec in sorted(captured.items(), key=lambda kv: (kv[0] == "mtp", int(kv[0]) if kv[0].isdigit() else 9999)):
        if not rec["x"]:
            print(f"[capture] WARNING: layer {lkey} captured 0 tokens, skipping")
            continue
        x_cat = torch.cat(rec["x"], dim=0)[:total_target_tokens].contiguous()
        ids_cat = torch.cat(rec["ids"], dim=0)[:total_target_tokens].contiguous()
        w_cat = torch.cat(rec["w"], dim=0)[:total_target_tokens].contiguous()
        out_p = out_dir / f"calib_{lkey}.pt"
        torch.save({"x": x_cat, "topk_ids": ids_cat, "topk_weights": w_cat}, out_p)

        # Quick coverage report
        counts = torch.bincount(ids_cat.reshape(-1).long(), minlength=info["num_experts"])
        min_n = int(counts.min())
        med_n = int(counts.median())
        zero_n = int((counts == 0).sum())
        summary["layers"][lkey] = {
            "file": out_p.name,
            "n_tokens": int(x_cat.shape[0]),
            "min_expert_tokens": min_n,
            "median_expert_tokens": med_n,
            "zero_experts": zero_n,
        }
        print(
            f"[capture] Saved {out_p.name}: N={x_cat.shape[0]:,}, D={x_cat.shape[1]}, "
            f"expert_toks min={min_n} med={med_n} zero={zero_n}"
        )
        rec["x"].clear()
        rec["ids"].clear()
        rec["w"].clear()

    (out_dir / "calib_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[capture] Done in {time.perf_counter() - t0:.1f}s -> {out_dir}")


# ---------------------------------------------------------------------------
# Hessian computation matching FITQ's exact coverage-blended formula
# ---------------------------------------------------------------------------

def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    if clamp_scale > 0.0:
        x = clamp_scale * torch.tanh(x / clamp_scale)
    return torch.clamp(x, min=0.0).square()


def _build_expert_token_index(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group `(token_idx, weight)` per expert using one vectorized sort.
    Returns `(tok_idx_sorted, w_sorted, offsets [E+1])` on CPU.
    """
    N, K = topk_ids.shape
    flat_e = topk_ids.reshape(-1).long()
    flat_t = torch.arange(N, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_t[order]
    w_sorted = flat_w[order]
    counts = torch.bincount(e_sorted, minlength=num_experts)
    offsets = torch.zeros((num_experts + 1,), dtype=torch.long)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return tok_sorted, w_sorted, offsets


@torch.no_grad()
def compute_w1_hessian_for_expert(
    x_dev: torch.Tensor,
    H_all: torch.Tensor,
    tok_idx: torch.Tensor,
    w_e: torch.Tensor,
    covN: float,
    moe_eps: float,
) -> tuple[torch.Tensor, float]:
    """FITQ coverage-blended w1 input Hessian `[D, D]` fp32:
    `H_e = alpha * (R_e / gbar_e) + (1 - alpha + moe_eps) * H_all`, `alpha = n_e / (n_e + covN)`.
    """
    n_e = int(tok_idx.numel())
    if n_e == 0:
        return (H_all * (1.0 + moe_eps)).to(torch.float32), 0.0
    xe = x_dev.index_select(0, tok_idx.to(x_dev.device)).float()
    we = w_e.to(x_dev.device)
    gbar = float((we * we).sum().item())
    if gbar <= 1e-30:
        return (H_all * (1.0 + moe_eps)).to(torch.float32), 0.0
    xw = xe * we.unsqueeze(1)
    R_e = (xw.T @ xw) / gbar
    alpha = float(n_e) / (float(n_e) + float(covN))
    beta = 1.0 - alpha + float(moe_eps)
    H_e = R_e.mul_(alpha).add_(H_all, alpha=beta)
    return H_e.to(torch.float32), alpha


@torch.no_grad()
def compute_w2_hessian_for_expert(
    x_dev: torch.Tensor,
    x_sub_dev: torch.Tensor,
    W1_q: torch.Tensor,
    tok_idx: torch.Tensor,
    w_e: torch.Tensor,
    clamp_scale: float,
    covN: float,
    moe_eps: float,
) -> torch.Tensor:
    """Exact sequential post-`W1_q` coverage-blended w2 input Hessian `[I_e, I_e]` fp32."""
    # Global fallback Ad_e on stratified subsample x_sub_dev [N_sub, D]
    h_sub = _clamped_relu2(x_sub_dev @ W1_q.T, clamp_scale)
    Ad = (h_sub.T @ h_sub) / max(int(x_sub_dev.shape[0]), 1)
    del h_sub

    n_e = int(tok_idx.numel())
    if n_e == 0:
        return (Ad * (1.0 + moe_eps)).to(torch.float32)

    # Compute routed activations in chunks to cap temporary VRAM
    I_e = W1_q.shape[0]
    Rd = torch.zeros((I_e, I_e), dtype=torch.float32, device=x_dev.device)
    we_dev = w_e.to(x_dev.device)
    gbar = float((we_dev * we_dev).sum().item())
    if gbar <= 1e-30:
        return (Ad * (1.0 + moe_eps)).to(torch.float32)

    step = 4096
    tok_dev = tok_idx.to(x_dev.device)
    for s0 in range(0, n_e, step):
        s1 = min(n_e, s0 + step)
        xe = x_dev.index_select(0, tok_dev[s0:s1]).float()
        he = _clamped_relu2(xe @ W1_q.T, clamp_scale)
        hw = he * we_dev[s0:s1].unsqueeze(1)
        Rd.addmm_(hw.T, hw)
        del xe, he, hw

    Rd.div_(gbar)
    alpha = float(n_e) / (float(n_e) + float(covN))
    beta = 1.0 - alpha + float(moe_eps)
    Rd.mul_(alpha).add_(Ad, alpha=beta)
    return Rd


# ---------------------------------------------------------------------------
# Subcommand 2: encode
# ---------------------------------------------------------------------------

def _align16(n: int) -> int:
    return (n + 15) // 16 * 16


def _write_manifest(out_dir: Path, header: dict[str, Any]) -> None:
    """Rebuild `manifest.json` from all completed `layer_*.meta.json` files."""
    layers_dict: dict[str, Any] = {}
    meta_files = sorted(
        out_dir.glob("layer_*.meta.json"),
        key=lambda p: (
            p.name == "layer_mtp.meta.json",
            int(p.name.removeprefix("layer_").removesuffix(".meta.json"))
            if p.name.removeprefix("layer_").removesuffix(".meta.json").isdigit()
            else 9999,
        ),
    )
    for mf in meta_files:
        lm = json.loads(mf.read_text(encoding="utf-8"))
        layers_dict[lm["lkey"]] = lm["layer_entry"]
    manifest = dict(header, layers=layers_dict)
    tmp = out_dir / f"manifest.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")


def _encode_one_layer(
    *,
    layer_spec: dict[str, Any],
    info: dict[str, Any],
    pool: SafetensorPool,
    calib_dir: Path,
    out_dir: Path,
    args: argparse.Namespace,
    dev: torch.device,
) -> dict[str, Any]:
    from fitq.convert.rounding import proxy_error
    from fitq.convert.twosided import Item, round_items
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import RHT, name_seed, rotate_hessian, rotate_weight, unrotate_weight
    from fitq.format.header import check_and_pack_rings, pack_signs

    lkey = layer_spec["lkey"]
    ck_prefix = layer_spec["ck_prefix"]
    D = info["hidden_size"]
    I_full = info["intermediate_size"]
    E = info["num_experts"]
    clamp_scale = info["clamp_scale"]

    bin_name = f"layer_{lkey}.bin"
    meta_path = out_dir / f"layer_{lkey}.meta.json"
    bin_path = out_dir / bin_name
    if meta_path.is_file() and bin_path.is_file() and not args.force:
        print(f"[encode] Layer {lkey} ({ck_prefix}) already exists -> skipping (use --force to re-encode)")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t_layer = time.perf_counter()

    # Load calibration activations (or fallback to last trunk layer if MTP has no separate calib)
    calib_path = calib_dir / f"calib_{lkey}.pt"
    if not calib_path.is_file() and layer_spec["is_mtp"] and args.mtp_fallback_calib:
        fallback_p = calib_dir / f"calib_{args.mtp_fallback_calib}.pt"
        print(f"[encode] Layer mtp: using fallback calib {fallback_p.name}")
        calib_path = fallback_p
    assert calib_path.is_file(), f"Missing calibration file: {calib_path}"

    cdata = torch.load(calib_path, map_location="cpu", weights_only=True)
    x_cpu: torch.Tensor = cdata["x"]  # [N_tok, D] bf16
    ids_cpu: torch.Tensor = cdata["topk_ids"]  # [N_tok, topk] i16
    w_cpu: torch.Tensor = cdata["topk_weights"]  # [N_tok, topk] fp16
    N_tok = int(x_cpu.shape[0])

    tok_sorted, w_sorted, offsets = _build_expert_token_index(ids_cpu, w_cpu, E)
    x_dev = x_cpu.to(device=dev)  # compact BF16 (~192 MiB for 131K x 768)
    # Global H_all in fp64 -> fp32
    H_all = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for s0 in range(0, N_tok, 8192):
        xb = x_dev[s0 : min(N_tok, s0 + 8192)].double()
        H_all.addmm_(xb.T, xb)
    H_all = (H_all / max(N_tok, 1)).to(torch.float32)

    # Stratified subsample for Ad_e global fallback in w2 Hessian
    n_sub = min(N_tok, args.w2_global_sub)
    sub_idx = torch.linspace(0, N_tok - 1, steps=n_sub, dtype=torch.long)
    x_sub_dev = x_dev.index_select(0, sub_idx.to(dev)).float()

    choice = CodeChoice(args.code, effort=args.effort)
    cd = choice.describe()
    L_bits = int(cd["L"])
    kS_bits = int(cd["kS"])
    unit_val = float(cd["unit"])
    nsteps = int(choice.nsteps)
    w_words = (nsteps * kS_bits + 31) // 32

    align = args.tp_div * args.rot_mid
    covN = float(args.cover_n if args.cover_n is not None else 2 * D)
    lut_dev = _FP4_LUT_CPU.to(dev)

    # Shared w1 input rotation across all E experts
    U_w1 = RHT(D, name_seed(f"L{lkey}.in.w1", args.seed), max_block=args.rot_in, device=dev)
    shared_w1_sign_bytes = pack_signs(U_w1.signs < 0).tobytes()

    print(
        f"[encode] Layer {lkey} ({ck_prefix}): E={E} D={D} I_full={I_full} "
        f"code={args.code}({args.effort}) align={align} rot=({U_w1.b},{args.rot_mid},{args.rot_out}) "
        f"N_tok={N_tok:,}",
        flush=True,
    )

    # Step 1: Dequantize + lossless variable-width slice all E experts into CPU RAM (compact!)
    # For Nano: 512 * (4096*768*2 * 4B) = ~12 GiB if all fp32 -> keep fp16/bf16 on CPU or load per-stage!
    # Even better: keep sliced W1_orig/W2_orig on CPU only for the live stage; for Flash (200 GiB/36 = 5.5 GiB MXFP4 = ~42 GiB fp32),
    # we NEVER hold all 512 experts in fp32 RAM! Instead:
    #   Pass 1 (Stage w1): chunk of `chunk_size` experts -> dequant W1 & W2 -> slice -> encode W1 -> save packed W1 + keep W1_q (bf16 CPU) + W2_sliced (bf16 CPU)!
    #     Memory for W1_q + W2_sliced in BF16 for Flash: 512 * 2 * 7168 * 1536 * 2B = 22.5 GiB (or 15 GiB after dead-neuron drop!).
    #     For Nano: 512 * 2 * 4096 * 768 * 2B = 6.0 GiB!
    #   Pass 2 (Stage w2): bucket experts by `I_e`, encode chunks of `chunk_size` experts using W1_q (exact post-quant activations) + W2_sliced!
    #     Zero re-dequantization, huge batch sizes for remote_pmsplit, bounded RAM!

    expert_I: list[int] = [0] * E
    expert_nlive: list[int] = [0] * E
    w1_packed: list[dict[str, Any]] = [None] * E  # type: ignore[list-item]
    w2_packed: list[dict[str, Any]] = [None] * E  # type: ignore[list-item]
    w1_q_cpu: list[torch.Tensor] = [None] * E     # type: ignore[list-item]
    w2_orig_cpu: list[torch.Tensor] = [None] * E  # type: ignore[list-item]
    w1_proxies: list[float] = []
    w2_proxies: list[float] = []

    # ---- PASS 1: Stage 0 (w1) ----
    t_w1 = time.perf_counter()
    for c0 in range(0, E, args.chunk_size):
        c1 = min(E, c0 + args.chunk_size)
        items: list[Item] = []
        aux: dict[str, tuple[int, int, RHT, torch.Tensor, torch.Tensor]] = {}
        for e in range(c0, c1):
            w1_u8 = pool.get(f"{ck_prefix}.experts.{e}.w1.weight")
            w1_s = pool.get(f"{ck_prefix}.experts.{e}.w1.weight_scale")
            w2_u8 = pool.get(f"{ck_prefix}.experts.{e}.w2.weight")
            w2_s = pool.get(f"{ck_prefix}.experts.{e}.w2.weight_scale")
            W1_full = dequant_mxfp4_matrix(w1_u8, w1_s, dev, lut_dev)
            W2_full = dequant_mxfp4_matrix(w2_u8, w2_s, dev, lut_dev)
            W1_e, W2_e, I_e, n_live = slice_and_interleave_live_neurons(
                W1_full, W2_full, align=align, rot_mid=args.rot_mid
            )
            del W1_full, W2_full
            expert_I[e] = I_e
            expert_nlive[e] = n_live
            # Store sliced W2 on CPU as fp16/fp32 (fp32 for Nano or fp16? Wait: MXFP4 values are exact in fp32,
            # bf16 would lose precision on small scales; store fp32 if total < 24 GiB else re-dequant in pass 2!)
            # Actually storing W2_e in fp32 for Nano is only 6 GiB; to stay tiny even on Flash (53 GiB host RAM),
            # we can store `live_idx` (or re-dequant W2 in Pass 2 directly from safetensors in 0.1s!)
            # WAIT: re-dequantizing W2 from safetensors in Pass 2 uses ZERO extra host RAM and takes <0.5s total!
            # We only store W1_q in fp16/bf16 on CPU (~3 GiB Nano, ~8 GiB Flash)!
            del W2_e

            t0_i, t1_i = int(offsets[e]), int(offsets[e + 1])
            H_e, _ = compute_w1_hessian_for_expert(
                x_dev, H_all, tok_sorted[t0_i:t1_i], w_sorted[t0_i:t1_i], covN, args.moe_eps
            )
            V_w1 = RHT(I_e, name_seed(f"L{lkey}.out.{e}.w1", args.seed), max_block=args.rot_mid, device=dev)
            Wr = rotate_weight(W1_e, U_w1, V_w1)
            Hr = rotate_hessian(H_e, U_w1)
            name = f"L{lkey}.e{e}.w1"
            q = choice.quantizer(name)
            items.append(Item(name=name, W=Wr, H=Hr, q=q, Hop=None, group=None, consume_w=True))
            aux[name] = (e, I_e, V_w1, W1_e, H_e)

        res = round_items(items, damp=args.damp, lazy=128)
        for it in items:
            r = res[it.name]
            e, I_e, V_w1, W1_e, H_e = aux[it.name]
            Q_orig = unrotate_weight(r.Q, U_w1, V_w1)
            p1 = float(proxy_error(W1_e, Q_orig, H_e))
            w1_proxies.append(p1)
            w1_q_cpu[e] = Q_orig.to(torch.bfloat16).cpu()

            st = r.states.long().cpu()  # [I_e//16, D//16, nsteps]
            words = check_and_pack_rings(
                it.name, st.reshape(-1, nsteps), L_bits, kS_bits, lambda i: f"{it.name}[{i}]"
            ).reshape(I_e // 16, D // 16, w_words)
            srow_fp16 = r.s.to(torch.float16).cpu().numpy()
            osign = pack_signs(V_w1.signs < 0)
            w1_packed[e] = {
                "words": np.ascontiguousarray(words, dtype=np.uint32).tobytes(),
                "srow": np.ascontiguousarray(srow_fp16, dtype=np.float16).tobytes(),
                "osign": osign.tobytes(),
                "rot_out": int(V_w1.b),
                "proxy": p1,
            }
            del Q_orig, W1_e, H_e
        del items, res, aux
        if (c1 % max(args.chunk_size * 4, 128) == 0) or c1 == E:
            dt = time.perf_counter() - t_w1
            print(
                f"  [L{lkey} w1] {c1}/{E} ({dt:.1f}s) | mean_I={np.mean(expert_I[:c1]):.1f}/{I_full} "
                f"| med_proxy={np.median(w1_proxies):.5f}",
                flush=True,
            )

    # ---- PASS 2: Stage 1 (w2), bucketed by I_e for maximal remote_pmsplit batching ----
    t_w2 = time.perf_counter()
    w2_chunk = args.w2_chunk_size if args.w2_chunk_size > 0 else (16 if I_full <= 4096 else 8)
    buckets: dict[int, list[int]] = defaultdict(list)
    for e in range(E):
        buckets[expert_I[e]].append(e)

    done_w2 = 0
    last_log_w2 = 0
    for I_e in sorted(buckets.keys()):
        es_in_bucket = buckets[I_e]
        for b0 in range(0, len(es_in_bucket), w2_chunk):
            es_chunk = es_in_bucket[b0 : b0 + w2_chunk]
            items = []
            aux2: dict[str, tuple[int, RHT, RHT, torch.Tensor, torch.Tensor]] = {}
            for e in es_chunk:
                w1_u8 = pool.get(f"{ck_prefix}.experts.{e}.w1.weight")
                w1_s = pool.get(f"{ck_prefix}.experts.{e}.w1.weight_scale")
                w2_u8 = pool.get(f"{ck_prefix}.experts.{e}.w2.weight")
                w2_s = pool.get(f"{ck_prefix}.experts.{e}.w2.weight_scale")
                W1_full = dequant_mxfp4_matrix(w1_u8, w1_s, dev, lut_dev)
                W2_full = dequant_mxfp4_matrix(w2_u8, w2_s, dev, lut_dev)
                _, W2_e, I_chk, _ = slice_and_interleave_live_neurons(
                    W1_full, W2_full, align=align, rot_mid=args.rot_mid
                )
                assert I_chk == I_e
                del W1_full, W2_full

                W1_q = w1_q_cpu[e].to(device=dev, dtype=torch.float32)
                t0_i, t1_i = int(offsets[e]), int(offsets[e + 1])
                H_w2 = compute_w2_hessian_for_expert(
                    x_dev, x_sub_dev, W1_q,
                    tok_sorted[t0_i:t1_i], w_sorted[t0_i:t1_i],
                    clamp_scale, covN, args.moe_eps,
                )
                del W1_q

                U_w2 = RHT(I_e, name_seed(f"L{lkey}.in.{e}.w2", args.seed), max_block=args.rot_mid, device=dev)
                V_w2 = RHT(D, name_seed(f"L{lkey}.out.{e}.w2", args.seed), max_block=args.rot_out, device=dev)
                Wr = rotate_weight(W2_e, U_w2, V_w2)
                Wr_ref = Wr.clone()  # [D, I_e] small (~12 MiB) for orthogonal proxy_error
                Hr = rotate_hessian(H_w2, U_w2)
                del H_w2, W2_e
                name = f"L{lkey}.e{e}.w2"
                q = choice.quantizer(name)
                items.append(Item(name=name, W=Wr, H=Hr, q=q, Hop=None, group=None, consume_w=True))
                aux2[name] = (e, U_w2, V_w2, Wr_ref, Hr)

            res = round_items(items, damp=args.damp, lazy=128)
            for it in items:
                r = res[it.name]
                e, U_w2, V_w2, Wr_ref, Hr = aux2[it.name]
                # Orthogonal invariance: proxy_error(W, Q, H) == proxy_error(Wr, r.Q, Hr)
                p2 = float(proxy_error(Wr_ref, r.Q, Hr))
                w2_proxies.append(p2)

                st = r.states.long().cpu()  # [D//16, I_e//16, nsteps]
                words = check_and_pack_rings(
                    it.name, st.reshape(-1, nsteps), L_bits, kS_bits, lambda i: f"{it.name}[{i}]"
                ).reshape(D // 16, I_e // 16, w_words)
                srow_fp16 = r.s.to(torch.float16).cpu().numpy()
                isign = pack_signs(U_w2.signs < 0)
                osign = pack_signs(V_w2.signs < 0)
                w2_packed[e] = {
                    "words": np.ascontiguousarray(words, dtype=np.uint32).tobytes(),
                    "srow": np.ascontiguousarray(srow_fp16, dtype=np.float16).tobytes(),
                    "isign": isign.tobytes(),
                    "osign": osign.tobytes(),
                    "rot_in": int(U_w2.b),
                    "rot_out": int(V_w2.b),
                    "proxy": p2,
                }
                w1_q_cpu[e] = None  # type: ignore[assignment]
                del Wr_ref, Hr
            done_w2 += len(es_chunk)
            del items, res, aux2
            if (done_w2 - last_log_w2 >= 64) or done_w2 == E:
                last_log_w2 = done_w2
                dt = time.perf_counter() - t_w2
                print(
                    f"  [L{lkey} w2] {done_w2}/{E} ({dt:.1f}s) | I_e={I_e} buckets={len(buckets)} "
                    f"| med_proxy={np.median(w2_proxies):.5f}",
                    flush=True,
                )
        torch.cuda.empty_cache()

    # ---- Write atomic binary `layer_<lkey>.bin` ----
    tmp_bin = out_dir / f"{bin_name}.tmp"
    expert_records: list[dict[str, Any]] = []
    cur_off = 0
    with open(tmp_bin, "wb") as f:
        def write_aligned(b: bytes) -> int:
            nonlocal cur_off
            pad = _align16(cur_off) - cur_off
            if pad:
                f.write(b"\x00" * pad)
                cur_off += pad
            off = cur_off
            f.write(b)
            cur_off += len(b)
            return off

        shared_w1_off = write_aligned(shared_w1_sign_bytes)
        for e in range(E):
            p1d = w1_packed[e]
            p2d = w2_packed[e]
            rec = {
                "e": e,
                "I": int(expert_I[e]),
                "n_live": int(expert_nlive[e]),
                "w1_code": args.code,
                "w2_code": args.code,
                "w1_unit": unit_val,
                "w2_unit": unit_val,
                "rot_w1_out": p1d["rot_out"],
                "rot_w2_in": p2d["rot_in"],
                "rot_w2_out": p2d["rot_out"],
                "w1_off": write_aligned(p1d["words"]),
                "w1_srow_off": write_aligned(p1d["srow"]),
                "w1_osign_off": write_aligned(p1d["osign"]),
                "w2_off": write_aligned(p2d["words"]),
                "w2_srow_off": write_aligned(p2d["srow"]),
                "w2_isign_off": write_aligned(p2d["isign"]),
                "w2_osign_off": write_aligned(p2d["osign"]),
            }
            expert_records.append(rec)

    os.replace(tmp_bin, bin_path)

    dt_total = time.perf_counter() - t_layer
    mean_I = float(np.mean(expert_I))
    mean_live = float(np.mean(expert_nlive))
    meta_obj = {
        "lkey": lkey,
        "stats": {
            "elapsed_s": round(dt_total, 2),
            "bin_bytes": cur_off,
            "mean_I": round(mean_I, 2),
            "mean_live": round(mean_live, 2),
            "saved_pct": round(100.0 * (1.0 - mean_I / I_full), 2),
            "w1_proxy_median": round(float(np.median(w1_proxies)), 6),
            "w1_proxy_p95": round(float(np.percentile(w1_proxies, 95)), 6),
            "w2_proxy_median": round(float(np.median(w2_proxies)), 6),
            "w2_proxy_p95": round(float(np.percentile(w2_proxies, 95)), 6),
        },
        "layer_entry": {
            "file": bin_name,
            "ck_prefix": ck_prefix,
            "n_experts": E,
            "hidden_size": D,
            "orig_intermediate_size": I_full,
            "shared_w1_rot_in": int(U_w1.b),
            "shared_w1_sign_in_off": int(shared_w1_off),
            "experts": expert_records,
        },
    }
    tmp_meta = out_dir / f"layer_{lkey}.meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    print(
        f"[encode] DONE Layer {lkey} ({ck_prefix}): {cur_off / 1024**2:.1f} MiB "
        f"| mean_I={mean_I:.1f}/{I_full} (-{100*(1-mean_I/I_full):.1f}% dead) "
        f"| proxy w1={np.median(w1_proxies):.5f} w2={np.median(w2_proxies):.5f} "
        f"| time={dt_total:.1f}s",
        flush=True,
    )
    del x_dev, x_sub_dev, H_all
    gc.collect()
    torch.cuda.empty_cache()
    return meta_obj


def cmd_encode(args: argparse.Namespace) -> None:
    if args.fitq_repo:
        sys.path.insert(0, str(Path(args.fitq_repo).resolve()))
    model_dir = Path(args.model_dir).resolve()
    calib_dir = Path(args.calib_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = discover_ml5_moe_layers(model_dir)
    want: set[str] | None = None
    if args.layers.strip().lower() != "all":
        want = {x.strip() for x in args.layers.split(",") if x.strip()}

    selected = [
        ls for ls in info["layers"]
        if (want is None or ls["lkey"] in want)
        and (args.include_mtp or not ls["is_mtp"] or (want is not None and "mtp" in want))
    ]
    assert selected, f"No layers matched --layers={args.layers}"

    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)

    manifest_header = {
        "format": "ml5_fitq_v1",
        "model": model_dir.name,
        "code": args.code,
        "effort": args.effort,
        "clamp_scale": info["clamp_scale"],
        "num_backbone_blocks": info["num_backbone_blocks"],
        "tp_div": args.tp_div,
        "rot_in": args.rot_in,
        "rot_mid": args.rot_mid,
        "rot_out": args.rot_out,
        "seed": args.seed,
    }

    remote_env = os.environ.get("FITQ_REMOTE_CONF") or os.environ.get("FITQ_REMOTE_PMSPLIT") or "none"
    print(
        f"[encode] Encoding {len(selected)} layers of {model_dir.name} on {dev} "
        f"({torch.cuda.get_device_name(dev)}) | remote={remote_env}",
        flush=True,
    )

    pool = SafetensorPool(model_dir, info["weight_map"])
    t_all = time.perf_counter()
    try:
        for ls in selected:
            _encode_one_layer(
                layer_spec=ls,
                info=info,
                pool=pool,
                calib_dir=calib_dir,
                out_dir=out_dir,
                args=args,
                dev=dev,
            )
            _write_manifest(out_dir, manifest_header)
    finally:
        pool.close()

    print(f"[encode] ALL {len(selected)} layers complete in {time.perf_counter() - t_all:.1f}s -> {out_dir}/manifest.json")


# ---------------------------------------------------------------------------
# Subcommand 3: verify-layer (TP=1 & TP=2 GPU kernel parity + MXFP4 accuracy)
# ---------------------------------------------------------------------------

@torch.no_grad()
def cmd_verify_layer(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ml5_fitq_moe as mfm

    out_dir = Path(args.out_dir).resolve()
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lkey = str(args.layer)
    l_meta = manifest["layers"][lkey]
    D = int(l_meta["hidden_size"])
    E = int(l_meta["n_experts"])
    clamp_scale = float(manifest.get("clamp_scale", 16.0))
    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)

    ops = mfm._load_fitq_ops()
    cdata = torch.load(Path(args.calib_dir) / f"calib_{lkey}.pt", map_location="cpu", weights_only=True)
    M = min(args.verify_tokens, cdata["x"].shape[0])
    x = cdata["x"][:M].to(device=dev, dtype=torch.bfloat16).contiguous()
    topk_ids = cdata["topk_ids"][:M].to(device=dev, dtype=torch.int32).contiguous()
    topk_w = cdata["topk_weights"][:M].to(device=dev, dtype=torch.float32).contiguous()
    topk = int(topk_ids.shape[1])

    # Run TP=1 kernel
    p1 = mfm._load_ml5_fitq_layer_for_tp(manifest_path, lkey, 0, 1, D, dev)
    ws1, _ = mfm._get_shared_workspace(dev, M, D, p1["max_I_loc"], topk, E)
    out_tp1 = torch.empty_like(x)
    ops.fitq_moe_relu2_fused(
        x, topk_ids, topk_w, p1["ptrs"], p1["meta"], p1["units"], p1["expert_map"],
        p1["shared_w1_sign"], p1["shared_w1_rot_in"], p1["max_I_loc"],
        clamp_scale, out_tp1, ws1, p1["w1_code_id"], p1["w2_code_id"],
    )

    # Run TP=2 shards and sum (exact AllReduce simulation!)
    out_tp2 = torch.zeros((M, D), dtype=torch.float32, device=dev)
    for r in range(2):
        pr = mfm._load_ml5_fitq_layer_for_tp(manifest_path, lkey, r, 2, D, dev)
        wsr, _ = mfm._get_shared_workspace(dev, M, D, pr["max_I_loc"], topk, E)
        outr = torch.empty_like(x)
        ops.fitq_moe_relu2_fused(
            x, topk_ids, topk_w, pr["ptrs"], pr["meta"], pr["units"], pr["expert_map"],
            pr["shared_w1_sign"], pr["shared_w1_rot_in"], pr["max_I_loc"],
            clamp_scale, outr, wsr, pr["w1_code_id"], pr["w2_code_id"],
        )
        out_tp2 += outr.float()

    tp_diff = float((out_tp1.float() - out_tp2).norm() / out_tp1.float().norm().clamp_min(1e-8))
    print(f"[verify] Layer {lkey} TP=1 vs TP=2 (M={M}): rel_l2={tp_diff:.6f} (expect <0.005 from A8 per-shard scale)")

    # Compare against original MXFP4 weights on the same M tokens!
    if args.model_dir:
        model_dir = Path(args.model_dir).resolve()
        info = discover_ml5_moe_layers(model_dir)
        pool = SafetensorPool(model_dir, info["weight_map"])
        lut_dev = _FP4_LUT_CPU.to(dev)
        ck_prefix = l_meta["ck_prefix"]
        out_ref = torch.zeros((M, D), dtype=torch.float32, device=dev)
        needed = sorted(set(topk_ids.cpu().reshape(-1).tolist()))
        w1_cache: dict[int, torch.Tensor] = {}
        w2_cache: dict[int, torch.Tensor] = {}
        for e in needed:
            w1_cache[e] = dequant_mxfp4_matrix(
                pool.get(f"{ck_prefix}.experts.{e}.w1.weight"),
                pool.get(f"{ck_prefix}.experts.{e}.w1.weight_scale"),
                dev, lut_dev,
            )
            w2_cache[e] = dequant_mxfp4_matrix(
                pool.get(f"{ck_prefix}.experts.{e}.w2.weight"),
                pool.get(f"{ck_prefix}.experts.{e}.w2.weight_scale"),
                dev, lut_dev,
            )
        xf = x.float()
        ids_l = topk_ids.cpu().tolist()
        w_l = topk_w.cpu().tolist()
        for m in range(M):
            for k in range(topk):
                e = ids_l[m][k]
                h = _clamped_relu2(w1_cache[e] @ xf[m], clamp_scale)
                out_ref[m] += w_l[m][k] * (w2_cache[e] @ h)
        pool.close()

        ref_n = out_ref.norm().clamp_min(1e-8)
        err_tp1 = float((out_tp1.float() - out_ref).norm() / ref_n)
        err_tp2 = float((out_tp2 - out_ref).norm() / ref_n)
        cos_tp1 = float(torch.nn.functional.cosine_similarity(out_tp1.float().reshape(1, -1), out_ref.reshape(1, -1)).item())
        cos_tp2 = float(torch.nn.functional.cosine_similarity(out_tp2.reshape(1, -1), out_ref.reshape(1, -1)).item())
        print(
            f"[verify] Layer {lkey} FITQ vs Stock MXFP4 (M={M}, {len(needed)} active experts): "
            f"TP1 rel_l2={err_tp1:.5f} cos={cos_tp1:.6f} | TP2 rel_l2={err_tp2:.5f} cos={cos_tp2:.6f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Mistral Large 5 variable-width FITQ encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture per-MoE-layer activations from stock model")
    p_cap.add_argument("--model-dir", required=True)
    p_cap.add_argument("--calib-file", required=True)
    p_cap.add_argument("--calib-dir", required=True)
    p_cap.add_argument("--n-tokens", type=int, default=131072)
    p_cap.add_argument("--seq-len", type=int, default=2048)
    p_cap.add_argument("--batch-seqs", type=int, default=4)
    p_cap.add_argument("--tp", type=int, default=1)
    p_cap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_cap.add_argument("--kv-cache-dtype", default="fp8_ds_mla")
    p_cap.add_argument("--dense-fp8", default="bf16")
    p_cap.add_argument("--capture-mtp", action="store_true")
    p_cap.add_argument("--seed", type=int, default=0)

    p_enc = sub.add_parser("encode", help="Encode MoE layers to variable-width FITQ binary format")
    p_enc.add_argument("--model-dir", required=True)
    p_enc.add_argument("--calib-dir", required=True)
    p_enc.add_argument("--out-dir", required=True)
    p_enc.add_argument("--fitq-repo", default=os.environ.get("FITQ_REPO", ""), help="Path to local Morrowmake/fitq clone (or set FITQ_REPO)")
    p_enc.add_argument("--code", default="t3")
    p_enc.add_argument("--effort", default="1x")
    p_enc.add_argument("--tp-div", type=int, default=2)
    p_enc.add_argument("--rot-in", type=int, default=128)
    p_enc.add_argument("--rot-mid", type=int, default=64)
    p_enc.add_argument("--rot-out", type=int, default=128)
    p_enc.add_argument("--damp", type=float, default=0.01)
    p_enc.add_argument("--moe-eps", type=float, default=0.01)
    p_enc.add_argument("--cover-n", type=int, default=None)
    p_enc.add_argument("--w2-global-sub", type=int, default=4096)
    p_enc.add_argument("--chunk-size", type=int, default=32)
    p_enc.add_argument("--w2-chunk-size", type=int, default=0, help="0=auto (16 for I<=4096, 8 for I>4096)")
    p_enc.add_argument("--layers", default="all")
    p_enc.add_argument("--include-mtp", action="store_true")
    p_enc.add_argument("--mtp-fallback-calib", default="")
    p_enc.add_argument("--gpu", type=int, default=0)
    p_enc.add_argument("--seed", type=int, default=0)
    p_enc.add_argument("--force", action="store_true")

    p_ver = sub.add_parser("verify-layer", help="Verify encoded layer on GPU (TP=1, TP=2, vs MXFP4)")
    p_ver.add_argument("--out-dir", required=True)
    p_ver.add_argument("--calib-dir", required=True)
    p_ver.add_argument("--model-dir", default="")
    p_ver.add_argument("--layer", required=True)
    p_ver.add_argument("--verify-tokens", type=int, default=32)
    p_ver.add_argument("--gpu", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "capture":
        cmd_capture(args)
    elif args.cmd == "encode":
        cmd_encode(args)
    elif args.cmd == "verify-layer":
        cmd_verify_layer(args)


if __name__ == "__main__":
    main()
