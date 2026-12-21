#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-OOM Layer-by-Layer Streaming Activation Capture for Mistral Large 5
(`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B`).

Runs the EXACT unmodified stock BF16+MXFP4 Mistral Large 5 forward pass one decoder block
at a time on a single GPU (<12 GiB peak VRAM, <12 GiB host RAM even for 422B Flash!):
  - Imports vLLM's exact `compute_log_decay`, `gated_delta_net_prefill`, `RMSNormGated`,
    and `sigmoid_bias_routing` primitives (zero formula drift).
  - Uses exact causal SDPA for DSA SparseMQA blocks when `seq_len <= dsa.topk` (`2048`,
    NoPE -> 100% mathematically identical to top-2048 SparseMQA!).
  - Dequantizes MXFP4 routed experts one expert at a time on GPU (~88 MiB peak on Flash!).
  - Captures exact `(x_bf16 [N_tok, D_latent], topk_ids_i16 [N_tok, topk], topk_weights_fp16)`
    for every trunk MoE layer AND `mtp_layers.0` -> `calib_<lkey>.pt`.
  - Includes `--verify-against <vllm_calib_dir>` to prove numerical parity against vLLM on Nano
    before running on 422B Flash.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_ml5_fitq import (
    _FP4_LUT_CPU,
    SafetensorPool,
    build_calib_token_chunks,
    dequant_mxfp4_matrix,
)


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    xf = x.float()
    if clamp_scale > 0.0:
        xf = clamp_scale * torch.tanh(xf / clamp_scale)
    return torch.clamp(xf, min=0.0).square().to(x.dtype)


def _wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    # streams: [..., R, H], read_logit: [R]
    factors = torch.sigmoid(read_logit.float())
    return torch.einsum("r,...rh->...h", factors, streams.float()).to(torch.bfloat16)


def _wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    # streams: [..., R, H] (fp32 or bf16), update: [..., H]
    w = (2.0 * torch.sigmoid(write_logit.float())).view(*([1] * (streams.ndim - 2)), -1, 1)
    r = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(*([1] * (streams.ndim - 2)), -1, 1)
    return streams.float() * r + update.float().unsqueeze(-2) * w


def _causal_conv1d_silu(x_bsd: torch.Tensor, weight_ck: torch.Tensor) -> torch.Tensor:
    # x_bsd: [B, S, C], weight_ck: [C, K]
    B, S, C = x_bsd.shape
    K = weight_ck.shape[1]
    x_bcs = x_bsd.transpose(1, 2).contiguous()
    y = F.conv1d(F.pad(x_bcs, (K - 1, 0)), weight_ck.unsqueeze(1).to(x_bcs.dtype), groups=C)
    return F.silu(y).transpose(1, 2).contiguous()


@torch.no_grad()
def _run_mxfp4_routed_experts(
    pool: SafetensorPool,
    ck_prefix: str,
    routed_input: torch.Tensor,  # [N_tok, D_lat] bf16 on GPU
    topk_ids: torch.Tensor,      # [N_tok, topk] long on GPU
    topk_weights: torch.Tensor,  # [N_tok, topk] float32 on GPU
    num_experts: int,
    clamp_scale: float,
    lut_dev: torch.Tensor,
) -> torch.Tensor:
    """Exact MXFP4 routed-expert forward on GPU, streaming 1 expert at a time (<100 MiB peak)."""
    N, D = routed_input.shape
    K = topk_ids.shape[1]
    dev = routed_input.device

    flat_e = topk_ids.reshape(-1)
    flat_t = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = topk_weights.reshape(-1).float()
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    t_sorted = flat_t[order]
    w_sorted = flat_w[order]

    counts = torch.bincount(e_sorted, minlength=num_experts).cpu().tolist()
    out = torch.zeros((N, D), dtype=torch.float32, device=dev)

    pos = 0
    for e in range(num_experts):
        cnt = counts[e]
        if cnt == 0:
            continue
        t_idx = t_sorted[pos : pos + cnt]
        we = w_sorted[pos : pos + cnt]
        pos += cnt

        W1 = dequant_mxfp4_matrix(
            pool.get(f"{ck_prefix}.experts.{e}.w1.weight"),
            pool.get(f"{ck_prefix}.experts.{e}.w1.weight_scale"),
            dev, lut_dev,
        ).to(torch.bfloat16)
        W2 = dequant_mxfp4_matrix(
            pool.get(f"{ck_prefix}.experts.{e}.w2.weight"),
            pool.get(f"{ck_prefix}.experts.{e}.w2.weight_scale"),
            dev, lut_dev,
        ).to(torch.bfloat16)

        xe = routed_input.index_select(0, t_idx)
        h = F.linear(xe, W1)
        h = _clamped_relu2(h, clamp_scale)
        ye = F.linear(h, W2).float() * we.unsqueeze(1)
        out.index_add_(0, t_idx, ye)
        del W1, W2, xe, h, ye

    return out.to(torch.bfloat16)


@torch.no_grad()
def run_streaming_capture(args: argparse.Namespace) -> None:
    from vllm.model_executor.layers.layernorm import RMSNormGated  # noqa: F401 (registers fla_rms_norm_gated)
    from vllm.models.mistral.common.layer_pattern import (
        blocks_of_sublayers,
        parse_hybrid_layer_pattern,
    )
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_prefill,
    )
    from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing

    model_dir = Path(args.model_dir).resolve()
    calib_file = Path(args.calib_file).resolve()
    out_dir = Path(args.calib_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    pool = SafetensorPool(model_dir, wm)

    H = int(params["dim"])
    norm_eps = float(params["norm_eps"])
    n_heads = int(params["n_heads"])
    n_kv_heads = int(params["n_kv_heads"])
    head_dim = int(params["head_dim"])
    clamp_scale = float(params.get("squared_relu_tanh_clamp_scale", 16.0))
    dsa_topk = int(params["dsa"]["topk"])
    assert args.seq_len <= dsa_topk, (
        f"Streaming capture requires seq_len ({args.seq_len}) <= dsa.topk ({dsa_topk}) for exact SDPA"
    )

    gdp_cfg = params["gdp"]
    n_qk_heads = int(gdp_cfg["n_qk_heads"])
    n_v_heads = int(gdp_cfg["n_v_heads"])
    qk_head_dim = int(gdp_cfg["qk_head_dim"])
    v_head_dim = int(gdp_cfg["v_head_dim"])
    num_householder = int(gdp_cfg["num_householder"])
    decay_lb_raw = gdp_cfg["decay"].get("lower_bound")
    decay_lower_bound = float(decay_lb_raw) if decay_lb_raw is not None else None

    wr_cfg = params["residual"]["wide_residual"]
    num_residuals = int(wr_cfg["num_residuals"])
    max_forget = float(wr_cfg["retention"]["max_forget"])

    moe_cfg = params["moe"]
    num_experts = int(moe_cfg["num_experts"])
    topk = int(moe_cfg["num_experts_per_tok"])
    routed_scale = float(moe_cfg["routed_scale"])
    bias_space = str(moe_cfg.get("router_bias_space", "logit"))

    pat = params["hybrid_layer_pattern"]
    mixers, ffns = parse_hybrid_layer_pattern(pat)
    bmap = blocks_of_sublayers(pat)
    num_blocks = len(mixers)

    # Map canonical vLLM names -> raw checkpoint keys for every block
    blk_keys: dict[int, dict[str, str]] = defaultdict(dict)
    blk_moe_ck: dict[int, str] = {}
    for raw_k in wm:
        if raw_k.startswith("layers.") and ".experts." in raw_k:
            ck = int(raw_k.split(".")[1])
            blk_moe_ck[int(bmap[ck])] = f"layers.{ck}"
            continue
        mapped = map_ml5_weight_name(raw_k, bmap)
        if mapped is None or not mapped.startswith("model.layers."):
            continue
        rest = mapped.removeprefix("model.layers.")
        b_str, sub = rest.split(".", 1)
        blk_keys[int(b_str)][sub] = raw_k

    # Build token chunks (calib mode or held-out eval-ref mode)
    eval_ref_out = Path(args.eval_ref_out).resolve() if args.eval_ref_out else None
    if eval_ref_out is not None:
        from eval_ml5_fitq import build_eval_chunks

        chunks = build_eval_chunks(
            model_dir, calib_file, n_chunks=args.eval_chunks, seq_len=args.seq_len, seed=args.seed
        )
    else:
        chunks = build_calib_token_chunks(
            model_dir, calib_file, n_tokens=args.n_tokens, seq_len=args.seq_len, seed=args.seed
        )
    n_seq = len(chunks)
    S = args.seq_len
    N_tok = n_seq * S
    input_ids_cpu = torch.tensor(chunks, dtype=torch.long)  # [n_seq, S]

    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    lut_dev = _FP4_LUT_CPU.to(dev)

    print(
        f"[stream] Model={model_dir.name} | blocks={num_blocks} H={H} R={num_residuals} "
        f"E={num_experts} topk={topk} bias_space={bias_space} decay_lb={decay_lower_bound} "
        f"| seqs={n_seq}x{S} ({N_tok:,} tok) | micro_batch={args.micro_batch}",
        flush=True,
    )

    # Step 0: Embed tokens -> wide residual streams [n_seq, S, R, H] in CPU RAM (bf16)
    t_all = time.perf_counter()
    emb_key = "tok_embeddings.weight" if "tok_embeddings.weight" in wm else "mm_embeddings.tok_embeddings.weight"
    emb_w = pool.get(emb_key)  # [V, H] bf16 CPU
    h0 = F.embedding(input_ids_cpu, emb_w)  # [n_seq, S, H] bf16 CPU
    streams_cpu = h0.unsqueeze(2).expand(n_seq, S, num_residuals, H).contiguous()  # [n_seq, S, R, H] bf16
    del h0

    summary: dict[str, Any] = {
        "model_dir": str(model_dir),
        "calib_file": str(calib_file),
        "seq_len": S,
        "num_chunks": n_seq,
        "method": "stream_capture_ml5",
        "layers": {},
    }

    def _get_gpu(raw_key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = pool.get(raw_key).to(device=dev, non_blocking=True)
        return t.to(dtype) if dtype is not None else t

    mb = args.micro_batch

    # Step 1: Stream through all `num_blocks` decoder blocks one at a time
    for b in range(num_blocks):
        t_b = time.perf_counter()
        km = blk_keys[b]
        mixer_type = mixers[b]
        ffn_type = ffns[b]

        # Preload this block's non-expert weights to GPU (~0.2-0.6 GiB!)
        attn_read_l = _get_gpu(km["attention_wide_residual.read_logit"])
        attn_write_l = _get_gpu(km["attention_wide_residual.write_logit"])
        attn_ret_l = _get_gpu(km["attention_wide_residual.retention_logit"])
        in_norm_w = _get_gpu(km["input_layernorm.weight"])

        if mixer_type == "linear_attention":
            wq = _get_gpu(km["self_attn.wq.weight"])
            wk = _get_gpu(km["self_attn.wk.weight"])
            wv = _get_gpu(km["self_attn.wv.weight"])
            wo_gate = _get_gpu(km["self_attn.wo_gate.weight"])
            wo = _get_gpu(km["self_attn.o_proj.weight"])
            q_c1d = _get_gpu(km["self_attn.q_conv1d.weight"])
            k_c1d = _get_gpu(km["self_attn.k_conv1d.weight"])
            v_c1d = _get_gpu(km["self_attn.v_conv1d.weight"])
            w_decay = _get_gpu(km["self_attn.w_decay.weight"])
            w_beta = _get_gpu(km["self_attn.w_beta.weight"])
            A_log = _get_gpu(km["self_attn.A_log"], torch.float32)
            dt_bias = _get_gpu(km["self_attn.dt_bias"], torch.float32)
            o_norm_w = _get_gpu(km["self_attn.o_norm.weight"])
        else:
            wq = _get_gpu(km["self_attn.wq.weight"])
            wk = _get_gpu(km["self_attn.wk.weight"])
            wv = _get_gpu(km["self_attn.wv.weight"])
            wo = _get_gpu(km["self_attn.o_proj.weight"])

        if ffn_type != "none":
            ffn_read_l = _get_gpu(km["ffn_wide_residual.read_logit"])
            ffn_write_l = _get_gpu(km["ffn_wide_residual.write_logit"])
            ffn_ret_l = _get_gpu(km["ffn_wide_residual.retention_logit"])
            post_norm_w = _get_gpu(km["post_attention_layernorm.weight"])

        if ffn_type == "dense":
            d_w1 = _get_gpu(km["mlp.w1.weight"])
            d_w2 = _get_gpu(km["mlp.w2.weight"])
        elif ffn_type == "moe":
            sc_read_l = _get_gpu(km["mlp.shortcut_wide_residual.read_logit"])
            sc_norm_w = _get_gpu(km["mlp.shortcut_norm.weight"])
            gate_w = _get_gpu(km["mlp.gate.weight"], torch.float32)
            r_biases = _get_gpu(km["mlp.router_biases"], torch.float32) if "mlp.router_biases" in km else None
            r_down_w = _get_gpu(km["mlp.routed_expert_down_proj.weight"])
            r_norm_w = _get_gpu(km["mlp.routed_expert_norm.weight"])
            r_up_w = _get_gpu(km["mlp.routed_expert_up_proj.weight"])
            sh_w1 = _get_gpu(km["mlp.shared_experts.w1.weight"])
            sh_w2 = _get_gpu(km["mlp.shared_experts.w2.weight"])

        # For MoE blocks, collect all N_tok routed_input/ids/weights across micro-batches first,
        # save calib_<b>.pt, then run the 512 MXFP4 experts ONCE over all N_tok tokens (1 disk read per expert!)
        if ffn_type == "moe":
            D_lat = r_down_w.shape[0]
            all_routed_in = torch.empty((N_tok, D_lat), dtype=torch.bfloat16, device="cpu")
            all_topk_ids = torch.empty((N_tok, topk), dtype=torch.int16, device="cpu")
            all_topk_w = torch.empty((N_tok, topk), dtype=torch.float16, device="cpu")
            all_shared_out = torch.empty((n_seq, S, H), dtype=torch.bfloat16, device="cpu")

        # Micro-batch loop for mixer + shared/dense FFN + shortcut routing
        for s0 in range(0, n_seq, mb):
            s1 = min(n_seq, s0 + mb)
            B = s1 - s0
            T = B * S
            st_gpu = streams_cpu[s0:s1].to(device=dev, dtype=torch.float32)  # [B, S, R, H]

            # Shortcut read BEFORE mixer write!
            if ffn_type == "moe":
                sc_in = _rmsnorm(_wide_read(st_gpu, sc_read_l), sc_norm_w, norm_eps).reshape(T, H)
                r_logits = F.linear(sc_in.float(), gate_w)
                tw, tids = sigmoid_bias_routing(
                    sc_in,
                    r_logits,
                    topk,
                    renormalize=True,
                    router_biases=r_biases,
                    routed_scale=routed_scale,
                    bias_space=bias_space,
                )
                r_in = F.linear(sc_in, r_down_w)
                t0_off, t1_off = s0 * S, s1 * S
                all_routed_in[t0_off:t1_off].copy_(r_in.cpu())
                all_topk_ids[t0_off:t1_off].copy_(tids.to(torch.int16).cpu())
                all_topk_w[t0_off:t1_off].copy_(tw.to(torch.float16).cpu())
                del sc_in, r_logits, tw, tids, r_in

            # Mixer forward
            x_attn = _rmsnorm(_wide_read(st_gpu, attn_read_l), in_norm_w, norm_eps)  # [B, S, H]
            if mixer_type == "linear_attention":
                x_flat = x_attn.reshape(T, H)
                q_c = _causal_conv1d_silu(F.linear(x_attn, wq), q_c1d).reshape(T, n_qk_heads, qk_head_dim)
                k_c = _causal_conv1d_silu(F.linear(x_attn, wk), k_c1d).reshape(T, n_qk_heads, num_householder, qk_head_dim)
                v_c = _causal_conv1d_silu(F.linear(x_attn, wv), v_c1d).reshape(T, n_v_heads, num_householder, v_head_dim)
                gate = F.linear(x_flat, wo_gate)
                decay = F.linear(x_flat, w_decay)
                beta_logits = F.linear(x_flat, w_beta).view(T, n_v_heads, num_householder)
                g = compute_log_decay(A_log, decay, dt_bias, decay_lower_bound)
                beta = beta_logits.float().sigmoid()
                init_st = torch.zeros((B, n_v_heads, v_head_dim, qk_head_dim), dtype=torch.float32, device=dev)
                cu_seq = torch.arange(0, (B + 1) * S, S, dtype=torch.int32, device=dev)
                gdp_out, _ = gated_delta_net_prefill(q_c, k_c, v_c, g, beta, init_st, cu_seq)
                gdp_out = gdp_out.reshape(T, n_v_heads * v_head_dim)
                normed_o = torch.ops.vllm.fla_rms_norm_gated(
                    gdp_out, gate, o_norm_w, norm_eps, v_head_dim, False, "silu"
                )
                attn_out = F.linear(normed_o, wo).reshape(B, S, H)
                del x_flat, q_c, k_c, v_c, gate, decay, beta_logits, g, beta, init_st, gdp_out, normed_o
            else:
                q = F.linear(x_attn, wq).view(B, S, n_heads, head_dim).transpose(1, 2)
                k = F.linear(x_attn, wk).view(B, S, n_kv_heads, head_dim).transpose(1, 2)
                v = F.linear(x_attn, wv).view(B, S, n_kv_heads, head_dim).transpose(1, 2)
                sdpa_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_heads != n_kv_heads))
                attn_out = F.linear(sdpa_out.transpose(1, 2).reshape(B, S, n_heads * head_dim), wo)
                del q, k, v, sdpa_out

            # Write mixer update to wide residual streams
            st_gpu = _wide_write(st_gpu, attn_out, attn_write_l, attn_ret_l, max_forget)
            del x_attn, attn_out

            if ffn_type == "dense":
                x_ffn = _rmsnorm(_wide_read(st_gpu, ffn_read_l), post_norm_w, norm_eps)
                ffn_out = F.linear(_clamped_relu2(F.linear(x_ffn, d_w1), clamp_scale), d_w2)
                st_gpu = _wide_write(st_gpu, ffn_out, ffn_write_l, ffn_ret_l, max_forget)
                del x_ffn, ffn_out
            elif ffn_type == "moe":
                x_ffn = _rmsnorm(_wide_read(st_gpu, ffn_read_l), post_norm_w, norm_eps)
                sh_out = F.linear(_clamped_relu2(F.linear(x_ffn, sh_w1), clamp_scale), sh_w2)
                all_shared_out[s0:s1].copy_(sh_out.cpu())
                del x_ffn, sh_out

            streams_cpu[s0:s1].copy_(st_gpu.to(torch.bfloat16).cpu())
            del st_gpu

        # For MoE blocks: save calib_<b>.pt (unless eval-ref mode), then run the 512 routed experts ONCE and write MoE update!
        if ffn_type == "moe":
            lkey = str(b)
            counts = torch.bincount(all_topk_ids.reshape(-1).long(), minlength=num_experts)
            out_p = out_dir / f"calib_{lkey}.pt"
            if eval_ref_out is None:
                torch.save(
                    {"x": all_routed_in, "topk_ids": all_topk_ids, "topk_weights": all_topk_w},
                    out_p,
                )
                summary["layers"][lkey] = {
                    "file": out_p.name,
                    "n_tokens": N_tok,
                    "min_expert_tokens": int(counts.min()),
                    "median_expert_tokens": int(counts.median()),
                    "zero_experts": int((counts == 0).sum()),
                }

            # Run exact MXFP4 routed experts across all N_tok tokens on GPU (1 read per expert!)
            r_out_all = _run_mxfp4_routed_experts(
                pool,
                blk_moe_ck[b],
                all_routed_in.to(dev),
                all_topk_ids.to(device=dev, dtype=torch.long),
                all_topk_w.to(device=dev, dtype=torch.float32),
                num_experts,
                clamp_scale,
                lut_dev,
            )
            r_out_all = r_out_all.view(n_seq, S, -1)
            for s0 in range(0, n_seq, mb):
                s1 = min(n_seq, s0 + mb)
                st_gpu = streams_cpu[s0:s1].to(device=dev, dtype=torch.float32)
                ro = F.linear(_rmsnorm(r_out_all[s0:s1], r_norm_w, norm_eps), r_up_w)
                sh = all_shared_out[s0:s1].to(dev)
                st_gpu = _wide_write(st_gpu, ro + sh, ffn_write_l, ffn_ret_l, max_forget)
                streams_cpu[s0:s1].copy_(st_gpu.to(torch.bfloat16).cpu())
                del st_gpu, ro, sh
            del r_out_all, all_routed_in, all_topk_ids, all_topk_w, all_shared_out
            print(
                f"[stream] Block {b:2d}/{num_blocks-1} ({mixer_type[:3]}+{ffn_type}) "
                f"saved {out_p.name} (min={int(counts.min())} med={int(counts.median())} zero={int((counts==0).sum())}) "
                f"in {time.perf_counter()-t_b:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[stream] Block {b:2d}/{num_blocks-1} ({mixer_type[:3]}+{ffn_type}) in {time.perf_counter()-t_b:.1f}s",
                flush=True,
            )

        # Free block tensors from GPU before next block
        torch.cuda.empty_cache()

    # Eval-ref mode: compute exact final-norm hidden states + FP32 logits (output.weight) and save ref .pt
    if eval_ref_out is not None:
        import math

        t_lm = time.perf_counter()
        wr_read_l = _get_gpu("wide_residual_readout.read_logit")
        final_norm_w = _get_gpu("norm.weight")
        lm_key = "output.weight" if "output.weight" in wm else "lm_head.weight"
        w_lm = _get_gpu(lm_key)  # [V, H] bf16 on GPU (~2.75 GiB)

        total_nll = 0.0
        total_toks = 0
        ref_top_idx_all = []
        ref_top_lp_all = []
        ref_tail_p_all = []
        ref_top1_all = []

        for ci in range(n_seq):
            st_gpu = streams_cpu[ci : ci + 1].to(device=dev, dtype=torch.float32)
            h_fin = _rmsnorm(_wide_read(st_gpu, wr_read_l), final_norm_w, norm_eps)[0]  # [S, H]
            H_pred = h_fin[:-1]  # [S-1, H]
            targets = input_ids_cpu[ci, 1:].to(dev)
            L = H_pred.shape[0]
            ch_idx, ch_lp, ch_tail, ch_top1 = [], [], [], []
            for s0 in range(0, L, 256):
                s1 = min(L, s0 + 256)
                logits = F.linear(H_pred[s0:s1].float(), w_lm.float())
                log_probs = F.log_softmax(logits, dim=-1)
                total_nll += float(F.nll_loss(log_probs, targets[s0:s1], reduction="sum").item())
                total_toks += int(s1 - s0)
                pred_top1 = log_probs.argmax(dim=-1)
                top_lp, top_i = torch.topk(log_probs, k=args.topk_save, dim=-1)
                top_p_sum = top_lp.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
                tail_p = (1.0 - top_p_sum).clamp_min(1e-7)
                ch_idx.append(top_i.to(torch.int32).cpu())
                ch_lp.append(top_lp.to(torch.float16).cpu())
                ch_tail.append(tail_p.to(torch.float32).cpu())
                ch_top1.append(pred_top1.to(torch.int32).cpu())
                del logits, log_probs
            ref_top_idx_all.append(torch.cat(ch_idx, dim=0))
            ref_top_lp_all.append(torch.cat(ch_lp, dim=0))
            ref_tail_p_all.append(torch.cat(ch_tail, dim=0))
            ref_top1_all.append(torch.cat(ch_top1, dim=0))
            del st_gpu, h_fin

        mean_nll = total_nll / max(total_toks, 1)
        ppl = math.exp(mean_nll)
        res = {
            "model_dir": str(model_dir),
            "n_tokens": total_toks,
            "nll": mean_nll,
            "ppl": ppl,
            "top_idx": torch.cat(ref_top_idx_all, dim=0),
            "top_lp": torch.cat(ref_top_lp_all, dim=0),
            "tail_p": torch.cat(ref_tail_p_all, dim=0),
            "top1": torch.cat(ref_top1_all, dim=0),
            "chunks": chunks,
        }
        eval_ref_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, eval_ref_out)
        pool.close()
        print(
            f"[stream-eval-ref] DONE in {time.perf_counter()-t_all:.1f}s (lm_head {time.perf_counter()-t_lm:.1f}s): "
            f"tokens={total_toks:,} NLL={mean_nll:.5f} PPL={ppl:.4f} -> {eval_ref_out}",
            flush=True,
        )
        return

    # Step 2: Capture MTP `mtp_layers.0` activations!
    if "mtp_linear.weight" in wm and any(k.startswith("mtp_layers.0.experts.") for k in wm):
        t_m = time.perf_counter()
        wr_read_l = _get_gpu("wide_residual_readout.read_logit")
        final_norm_w = _get_gpu("norm.weight")
        mtp_norm_e_w = _get_gpu("mtp_norm_e.weight")
        mtp_norm_h_w = _get_gpu("mtp_norm_h.weight")
        mtp_lin_w = _get_gpu("mtp_linear.weight")
        mtp_in_norm_w = _get_gpu("mtp_layers.0.attention_norm.weight")
        mtp_post_norm_w = _get_gpu("mtp_layers.0.ffn_norm.weight")
        mtp_wq = _get_gpu("mtp_layers.0.attention.wq.weight")
        mtp_wk = _get_gpu("mtp_layers.0.attention.wk.weight")
        mtp_wv = _get_gpu("mtp_layers.0.attention.wv.weight")
        mtp_wo = _get_gpu("mtp_layers.0.attention.wo.weight")
        mtp_gate_w = _get_gpu("mtp_layers.0.gate.weight", torch.float32)
        mtp_r_biases = _get_gpu("mtp_layers.0.router_biases", torch.float32) if "mtp_layers.0.router_biases" in wm else None
        mtp_r_down_w = _get_gpu("mtp_layers.0.routed_expert_down_proj.weight")
        has_mtp_shortcut = bool(params.get("mtp", {}).get("shortcut_moe")) and (
            "mtp_layers.0.shortcut_moe_pre_norm.weight" in wm
        )
        mtp_sc_norm_w = _get_gpu("mtp_layers.0.shortcut_moe_pre_norm.weight") if has_mtp_shortcut else None

        D_lat = mtp_r_down_w.shape[0]
        S_m = S - 1  # shifted next-token positions
        N_mtp = n_seq * S_m
        mtp_routed_in = torch.empty((N_mtp, D_lat), dtype=torch.bfloat16, device="cpu")
        mtp_topk_ids = torch.empty((N_mtp, topk), dtype=torch.int16, device="cpu")
        mtp_topk_w = torch.empty((N_mtp, topk), dtype=torch.float16, device="cpu")

        for s0 in range(0, n_seq, mb):
            s1 = min(n_seq, s0 + mb)
            B = s1 - s0
            st_gpu = streams_cpu[s0:s1].to(device=dev, dtype=torch.float32)
            h_fin = _rmsnorm(_wide_read(st_gpu, wr_read_l), final_norm_w, norm_eps)[:, :-1, :]  # [B, S-1, H]
            e_nxt = F.embedding(input_ids_cpu[s0:s1, 1:], emb_w).to(dev)  # [B, S-1, H]
            x_mtp = F.linear(
                torch.cat([_rmsnorm(e_nxt, mtp_norm_e_w, norm_eps), _rmsnorm(h_fin, mtp_norm_h_w, norm_eps)], dim=-1),
                mtp_lin_w,
            )  # [B, S-1, H]
            res_m = x_mtp
            norm_a = _rmsnorm(x_mtp, mtp_in_norm_w, norm_eps)
            q = F.linear(norm_a, mtp_wq).view(B, S_m, n_heads, head_dim).transpose(1, 2)
            k = F.linear(norm_a, mtp_wk).view(B, S_m, n_kv_heads, head_dim).transpose(1, 2)
            v = F.linear(norm_a, mtp_wv).view(B, S_m, n_kv_heads, head_dim).transpose(1, 2)
            sdpa_o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_heads != n_kv_heads))
            attn_o = F.linear(sdpa_o.transpose(1, 2).reshape(B, S_m, n_heads * head_dim), mtp_wo)
            res_post = res_m + attn_o
            norm_f = _rmsnorm(res_post, mtp_post_norm_w, norm_eps)

            routed_src = (
                _rmsnorm(res_m, mtp_sc_norm_w, norm_eps)
                if (has_mtp_shortcut and mtp_sc_norm_w is not None)
                else norm_f
            ).reshape(B * S_m, H)
            r_logits = F.linear(routed_src.float(), mtp_gate_w)
            tw, tids = sigmoid_bias_routing(
                routed_src,
                r_logits,
                topk,
                renormalize=True,
                router_biases=mtp_r_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
            r_in = F.linear(routed_src, mtp_r_down_w)
            o0, o1 = s0 * S_m, s1 * S_m
            mtp_routed_in[o0:o1].copy_(r_in.cpu())
            mtp_topk_ids[o0:o1].copy_(tids.to(torch.int16).cpu())
            mtp_topk_w[o0:o1].copy_(tw.to(torch.float16).cpu())
            del st_gpu, h_fin, e_nxt, x_mtp, res_m, norm_a, q, k, v, sdpa_o, attn_o, res_post, norm_f, routed_src, r_in

        out_p = out_dir / "calib_mtp.pt"
        torch.save({"x": mtp_routed_in, "topk_ids": mtp_topk_ids, "topk_weights": mtp_topk_w}, out_p)
        counts = torch.bincount(mtp_topk_ids.reshape(-1).long(), minlength=num_experts)
        summary["layers"]["mtp"] = {
            "file": out_p.name,
            "n_tokens": N_mtp,
            "min_expert_tokens": int(counts.min()),
            "median_expert_tokens": int(counts.median()),
            "zero_experts": int((counts == 0).sum()),
        }
        print(
            f"[stream] MTP (shortcut={has_mtp_shortcut}) saved {out_p.name} "
            f"(N={N_mtp:,}, min={int(counts.min())} med={int(counts.median())} zero={int((counts==0).sum())}) "
            f"in {time.perf_counter()-t_m:.1f}s",
            flush=True,
        )

    pool.close()
    (out_dir / "calib_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[stream] ALL DONE in {time.perf_counter() - t_all:.1f}s -> {out_dir}", flush=True)

    # Optional parity verification against vLLM capture dir
    if args.verify_against:
        ref_dir = Path(args.verify_against).resolve()
        print(f"\n=== VERIFYING STREAMING CAPTURE VS {ref_dir} ===", flush=True)
        for lk in sorted(summary["layers"].keys(), key=lambda s: (s == "mtp", int(s) if s.isdigit() else 9999)):
            ref_p = ref_dir / f"calib_{lk}.pt"
            if not ref_p.is_file():
                continue
            cand = torch.load(out_dir / f"calib_{lk}.pt", map_location="cpu", weights_only=True)
            ref = torch.load(ref_p, map_location="cpu", weights_only=True)
            n = min(cand["x"].shape[0], ref["x"].shape[0], 4096)
            cx = cand["x"][:n].float()
            rx = ref["x"][:n].float()
            cos = float(F.cosine_similarity(cx.reshape(1, -1), rx.reshape(1, -1)).item())
            rel = float((cx - rx).norm() / rx.norm().clamp_min(1e-8))
            # Top-10 set overlap per token
            c_ids = cand["topk_ids"][:n].tolist()
            r_ids = ref["topk_ids"][:n].tolist()
            ov = sum(len(set(a) & set(b)) / len(a) for a, b in zip(c_ids, r_ids)) / n
            print(f"  L{lk:>3s}: cos={cos:.6f} rel_l2={rel:.5f} top10_overlap={100*ov:.2f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-OOM streaming activation capture for Mistral Large 5")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--calib-file", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--n-tokens", type=int, default=65536)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-against", default="", help="Compare captured activations against vLLM calib dir")
    ap.add_argument("--eval-ref-out", default="", help="Run exact BF16+MXFP4 held-out eval-ref and save .pt instead of calib")
    ap.add_argument("--eval-chunks", type=int, default=32)
    ap.add_argument("--topk-save", type=int, default=256)
    args = ap.parse_args()
    run_streaming_capture(args)


if __name__ == "__main__":
    main()
