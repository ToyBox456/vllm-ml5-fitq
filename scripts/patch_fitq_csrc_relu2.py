#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent patcher + builder adding 2-matrix tanh-clamped ReLU^2 +
per-expert variable intermediate width (I_e) MoE support to `_fitq_C`.

Adds:
  - `_fitq_C.fitq_moe_relu2_workspace_size(max_rows, hidden_size, max_intermediate_size, topk, local_experts)`
  - `_fitq_C.fitq_moe_relu2_fused(x, topk_ids, topk_weights, expert_ptrs, expert_meta,
        expert_units, expert_map, shared_w1_sign_in, shared_w1_rot_in,
        max_intermediate_size, clamp_scale, out, workspace, w1_code_id=-1, w2_code_id=-1)`

Existing SwiGLU `_fitq_C.fitq_moe_fused` is preserved bit-for-bit untouched.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _load_orig(path: Path) -> str:
    orig = path.with_suffix(path.suffix + ".orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    return orig.read_text(encoding="utf-8")


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"[{tag}] expected 1 occurrence, got {n}")
    return src.replace(old, new, 1)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def patch_ops_h(csrc_dir: Path) -> None:
    p = csrc_dir / "ops.h"
    src = _load_orig(p)
    src = _replace_once(
        src,
        "void fitq_moe_fused_cuda(\n",
        """int64_t fitq_moe_relu2_workspace_size(
    int64_t max_rows, int64_t hidden_size, int64_t max_intermediate_size,
    int64_t topk, int64_t local_experts);

void fitq_moe_relu2_fused_cuda(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor expert_ptrs, torch::Tensor expert_meta,
    torch::Tensor expert_units, torch::Tensor expert_map,
    c10::optional<torch::Tensor> shared_w1_sign_in, int64_t shared_w1_rot_in,
    int64_t max_intermediate_size, double clamp_scale, torch::Tensor out,
    torch::Tensor workspace, int64_t w1_code_id, int64_t w2_code_id);

void fitq_moe_fused_cuda(\n""",
        "ops.h:decls",
    )
    _atomic_write(p, src)
    print(f"[PATCH OK] {p}")


def patch_module_cpp(csrc_dir: Path) -> None:
    p = csrc_dir / "module.cpp"
    src = _load_orig(p)
    src = _replace_once(
        src,
        '  m.def("fitq_moe_fused(Tensor x, Tensor topk_ids, Tensor topk_weights, "',
        '  m.def("fitq_moe_relu2_workspace_size(int max_rows, int hidden_size, "\n'
        '        "int max_intermediate_size, int topk, int local_experts) -> int",\n'
        '        &fitq::fitq_moe_relu2_workspace_size);\n'
        '  m.def("fitq_moe_relu2_fused(Tensor x, Tensor topk_ids, Tensor topk_weights, "\n'
        '        "Tensor expert_ptrs, Tensor expert_meta, Tensor expert_units, "\n'
        '        "Tensor expert_map, Tensor? shared_w1_sign_in, int shared_w1_rot_in, "\n'
        '        "int max_intermediate_size, float clamp_scale, Tensor(a!) out, "\n'
        '        "Tensor(b!) workspace, int w1_code_id=-1, int w2_code_id=-1) -> ()");\n'
        '  m.def("fitq_moe_fused(Tensor x, Tensor topk_ids, Tensor topk_weights, "',
        "module.cpp:def",
    )
    src = _replace_once(
        src,
        '  m.impl("fitq_moe_fused", &fitq::fitq_moe_fused_cuda);',
        '  m.impl("fitq_moe_relu2_fused", &fitq::fitq_moe_relu2_fused_cuda);\n'
        '  m.impl("fitq_moe_fused", &fitq::fitq_moe_fused_cuda);',
        "module.cpp:impl",
    )
    _atomic_write(p, src)
    print(f"[PATCH OK] {p}")


_RELU2_CUDA_BLOCK = r"""
// ============================================================================
// 2-matrix Clamped-ReLU^2 + Per-Expert Variable Intermediate Width (I_e) MoE
// (Mistral Large 5 / NemoChonk: w1 [I_e, D] -> relu(c*tanh(x/c))^2 -> w2 [D, I_e])
// ============================================================================

__global__ void __launch_bounds__(128, 6) moe_smallm_n128_t3_var_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t max_N,
    int64_t a_row_stride,
    int64_t out_row_stride,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  constexpr int kW = MoeCodeConst<kT3>::kW;  // 24
  constexpr int kC256 = MoeCodeConst<kT3>::kC256;
  __shared__ int64_t s_row_idx[8];
  __shared__ float s_am[8];
  __shared__ int32_t s_sa[8];
  union SharedT3 {
    __align__(16) uint32_t s_w[4][2][384];
    __align__(16) float s_out[8 * kMoeOutStride];
  };
  __shared__ SharedT3 smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int phase = lane & 3;
  const int col4 = phase * 4;

  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= max_N || total_tiles <= 0) return;

  const int nt0 = static_cast<int>(n0 / 16) + warp * 2;
  const int nt1 = nt0 + 1;

  // Precompute loop-invariant kT3 (kRate=12, L=32, W=24, Bc=768) SMEM decode indices
  const uint32_t syav_val = syav_k(phase);
  int s0_top = (lane + 1) * 12 - 32;
  if (s0_top < 0) s0_top += 768;
  const int wi0 = s0_top >> 5;
  const int wn0 = (wi0 + 1 == kW) ? 0 : (wi0 + 1);
  const uint32_t bo = static_cast<uint32_t>(s0_top & 31);

  const int s0_bot = (32 + lane + 1) * 12 - 32;
  const int wi1 = s0_bot >> 5;
  const int wn1 = (wi1 + 1 == kW) ? 0 : (wi1 + 1);

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const int64_t K_e = meta[1];
    const int64_t N_e = meta[2];
    // CTA-uniform skip for tiles past this expert's active width N_e.
    if (n0 >= N_e) continue;

    const int tiles_k = static_cast<int>(K_e / 16);
    const int tiles_n = static_cast<int>(N_e / 16);
    const bool valid_nt0 = (nt0 < tiles_n);
    const bool valid_nt1 = (nt1 < tiles_n);

    if (tid < row_count) {
      const int pos = row_start + tid;
      const int64_t r_idx = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
      s_row_idx[tid] = r_idx;
      s_am[tid] = amax[r_idx];
      s_sa[tid] = sum_a[r_idx];
    }
    __syncthreads();

    int32_t acc0[2][4] = {};
    int32_t acc1[2][4] = {};

    if (valid_nt0) {
      const uint32_t* weights = reinterpret_cast<const uint32_t*>(
          expert_ptrs[(static_cast<int64_t>(local_e) * 2 + stage_id) * 4]);
      const uint32_t* w0_base =
          weights + static_cast<int64_t>(nt0) * static_cast<int64_t>(tiles_k) * kW;
      const uint32_t* w1_base =
          valid_nt1 ? (weights + static_cast<int64_t>(nt1) * static_cast<int64_t>(tiles_k) * kW)
                    : w0_base;
      const bool has_row = (group < row_count);
      const int8_t* a_row_base = has_row ? (a_i8 + s_row_idx[group] * a_row_stride) : nullptr;

      auto dec_smem = [&](const uint32_t* w, uint32_t& b_top, uint32_t& b_bot) {
        const uint32_t x0 = __funnelshift_l(w[wn0], w[wi0], bo);
        const uint32_t x1 = __funnelshift_l(w[wn1], w[wi1], bo);
        const uint32_t r0 = x0 * syav_val;
        const uint32_t r1 = x1 * syav_val;
        b_top = (r0 & 0x87878787u) * 0x11u + r0;
        b_bot = (r1 & 0x87878787u) * 0x11u + r1;
      };

      auto issue16 = [&](const uint32_t* wb, int kt0, int stg) {
        const uint32_t* src = wb + static_cast<int64_t>(kt0) * kW;
        uint32_t* dst = smem.s_w[warp][stg];
        cp_async16_m(smem_u32_m(dst + (0 + lane) * 4), src + (0 + lane) * 4, true);
        cp_async16_m(smem_u32_m(dst + (32 + lane) * 4), src + (32 + lane) * 4, true);
        cp_async16_m(smem_u32_m(dst + (64 + lane) * 4), src + (64 + lane) * 4, true);
        cp_async_commit_m();
      };

      auto consume16 = [&](int kt0, int stg, int32_t (&acc)[2][4]) {
        __syncwarp();
        const uint32_t* sw = smem.s_w[warp][stg];
#pragma unroll 4
        for (int sub = 0; sub < 8; ++sub) {
          const int64_t k0 = static_cast<int64_t>(kt0 + sub * 2) * 16;
          uint32_t a_frag[4] = {};
          if (has_row) {
            a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + col4));
            a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + 16 + col4));
          }
          uint32_t b0_top, b0_bot, b1_top, b1_bot;
          dec_smem(sw + (sub * 2) * kW, b0_top, b0_bot);
          dec_smem(sw + (sub * 2 + 1) * kW, b1_top, b1_bot);
          mma_m16n8k32_m(acc[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc[1], a_frag, b0_bot, b1_bot);
        }
        __syncwarp();
      };

      const int n_chunks = tiles_k / 16;
      if (n_chunks > 0) {
        issue16(w0_base, 0, 0);
        for (int c = 0; c < n_chunks; ++c) {
          if (valid_nt1) {
            issue16(w1_base, c * 16, 1);
            cp_async_wait_m<1>();
            consume16(c * 16, 0, acc0);
            if (c + 1 < n_chunks) {
              issue16(w0_base, (c + 1) * 16, 0);
              cp_async_wait_m<1>();
            } else {
              cp_async_wait_m<0>();
            }
            consume16(c * 16, 1, acc1);
          } else {
            if (c + 1 < n_chunks) {
              issue16(w0_base, (c + 1) * 16, (c + 1) & 1);
              cp_async_wait_m<1>();
            } else {
              cp_async_wait_m<0>();
            }
            consume16(c * 16, c & 1, acc0);
          }
        }
      }

      for (int st = n_chunks * 16; st < tiles_k; st += 2) {
        const bool has_second = (st + 1) < tiles_k;
        const int64_t k0 = static_cast<int64_t>(st) * 16;
        uint32_t a_frag[4] = {};
        if (has_row) {
          a_frag[0] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + col4));
          if (has_second) {
            a_frag[2] = __ldg(reinterpret_cast<const uint32_t*>(a_row_base + k0 + 16 + col4));
          }
        }
        const uint32_t* wt0 = w0_base + static_cast<int64_t>(st) * kW;
        uint32_t b0_top = decode_tile256_step<kT3>(wt0, lane);
        uint32_t b0_bot = decode_tile256_step<kT3>(wt0, 32 + lane);
        uint32_t b1_top = has_second ? decode_tile256_step<kT3>(wt0 + kW, lane) : 0u;
        uint32_t b1_bot = has_second ? decode_tile256_step<kT3>(wt0 + kW, 32 + lane) : 0u;
        mma_m16n8k32_m(acc0[0], a_frag, b0_top, b1_top);
        mma_m16n8k32_m(acc0[1], a_frag, b0_bot, b1_bot);
        if (valid_nt1) {
          const uint32_t* wt1 = w1_base + static_cast<int64_t>(st) * kW;
          b0_top = decode_tile256_step<kT3>(wt1, lane);
          b0_bot = decode_tile256_step<kT3>(wt1, 32 + lane);
          b1_top = has_second ? decode_tile256_step<kT3>(wt1 + kW, lane) : 0u;
          b1_bot = has_second ? decode_tile256_step<kT3>(wt1 + kW, 32 + lane) : 0u;
          mma_m16n8k32_m(acc1[0], a_frag, b0_top, b1_top);
          mma_m16n8k32_m(acc1[1], a_frag, b0_bot, b1_bot);
        }
      }
    }
    __syncthreads();  // Reuse smem.s_w as smem.s_out

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (group < row_count) {
      const int col_pair = phase * 2;
      const float am = s_am[group];
      const int32_t sa = s_sa[group];
      auto store_nt = [&](int nt_local, const int32_t (&acc)[2][4]) {
        const int lc0 = nt_local * 16 + col_pair;
        const int lc1 = lc0 + 1;
        const int lc2 = lc0 + 8;
        const int lc3 = lc2 + 1;
        const int64_t gc0 = n0 + lc0;
        const int64_t gc1 = n0 + lc1;
        const int64_t gc2 = n0 + lc2;
        const int64_t gc3 = n0 + lc3;
        if (gc0 < N_e) {
          smem.s_out[group * kMoeOutStride + lc0] = fitq_a8_epilogue_val(
              acc[0][0], sa, kC256, am, unit, __half2float(s_row[gc0]), kT3);
        }
        if (gc1 < N_e) {
          smem.s_out[group * kMoeOutStride + lc1] = fitq_a8_epilogue_val(
              acc[0][1], sa, kC256, am, unit, __half2float(s_row[gc1]), kT3);
        }
        if (gc2 < N_e) {
          smem.s_out[group * kMoeOutStride + lc2] = fitq_a8_epilogue_val(
              acc[1][0], sa, kC256, am, unit, __half2float(s_row[gc2]), kT3);
        }
        if (gc3 < N_e) {
          smem.s_out[group * kMoeOutStride + lc3] = fitq_a8_epilogue_val(
              acc[1][1], sa, kC256, am, unit, __half2float(s_row[gc3]), kT3);
        }
      };
      if (valid_nt0) store_nt(warp * 2, acc0);
      if (valid_nt1) store_nt(warp * 2 + 1, acc1);
    }
    __syncthreads();

    epilogue_rot_out_and_store_strided<__nv_bfloat16, kMoeOutStride>(
        smem.s_out, row_count, static_cast<int>(n0), static_cast<int>(N_e),
        rot_out, out_signs, out, row_start, out_row_stride, tid, 4);
    __syncthreads();
  }
}

template <int kBM, int kCodeId>
__global__ void __launch_bounds__((kBM >= 64) ? 256 : 128, (kBM == 128) ? 1 : 2)
moe_grouped_gemm_code_var_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t max_N,
    int64_t a_row_stride,
    int64_t out_row_stride,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int64_t s_row_idx[kBM];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= max_N || total_tiles <= 0) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const int64_t K_e = meta[1];
    const int64_t N_e = meta[2];
    if (n0 >= N_e) continue;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (tid < row_count) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    moe_gemm_tile_impl<kBM, kCodeId>(
        smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs,
        unit, rot_out, K_e, N_e, n0, row_start, row_count, out,
        a_row_stride, out_row_stride);
  }
}

template <int kBM>
__global__ void __launch_bounds__((kBM >= 64) ? 256 : 128, (kBM == 128) ? 1 : 2)
moe_grouped_gemm_var_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_assign_ids,
    const int4* __restrict__ tile_table,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    const float* __restrict__ expert_units,
    int stage_id,
    int64_t max_N,
    int64_t a_row_stride,
    int64_t out_row_stride,
    int64_t topk,
    bool gather_by_topk,
    __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int64_t s_row_idx[kBM];

  const int tid = threadIdx.x;
  const int total_tiles = route_table[1];
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kMoeBN;
  if (n0 >= max_N || total_tiles <= 0) return;

  for (int tile_idx = blockIdx.y; tile_idx < total_tiles; tile_idx += gridDim.y) {
    const int4 tile = tile_table[tile_idx];
    const int local_e = tile.x;
    const int row_start = tile.y;
    const int row_count = tile.z;

    const int64_t* meta = expert_meta + (static_cast<int64_t>(local_e) * 2 + stage_id) * 6;
    const int64_t K_e = meta[1];
    const int64_t N_e = meta[2];
    if (n0 >= N_e) continue;

    const int64_t* ptrs = expert_ptrs + (static_cast<int64_t>(local_e) * 2 + stage_id) * 4;
    const void* weights = reinterpret_cast<const void*>(ptrs[0]);
    const __half* s_row = reinterpret_cast<const __half*>(ptrs[1]);
    const uint32_t* out_signs = reinterpret_cast<const uint32_t*>(ptrs[3]);
    const int code_id = static_cast<int>(meta[0]);
    const int rot_out = static_cast<int>(meta[4]);
    const float unit = expert_units[static_cast<int64_t>(local_e) * 2 + stage_id];

    if (tid < row_count) {
      const int pos = row_start + tid;
      s_row_idx[tid] = gather_by_topk ? (sorted_assign_ids[pos] / topk) : pos;
    }
    __syncthreads();

    switch (code_id) {
      case kT2:
        moe_gemm_tile_impl<kBM, kT2>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT2p5:
        moe_gemm_tile_impl<kBM, kT2p5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT3:
        moe_gemm_tile_impl<kBM, kT3>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT3p5:
        moe_gemm_tile_impl<kBM, kT3p5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT4:
        moe_gemm_tile_impl<kBM, kT4>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT5:
        moe_gemm_tile_impl<kBM, kT5>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kT6:
        moe_gemm_tile_impl<kBM, kT6>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
      case kPlain8:
        moe_gemm_tile_impl<kBM, kPlain8>(smem, s_row_idx, a_i8, amax, sum_a, weights, s_row, out_signs, unit, rot_out, K_e, N_e, n0, row_start, row_count, out, a_row_stride, out_row_stride);
        break;
    }
  }
}

"""

_RELU2_DISPATCH_AND_HOST_BLOCK = r"""
template <int kBM, typename Fn>
void dispatch_moe_gemm_var_code(
    int code_id, dim3 grid, size_t smem_fallback, cudaStream_t stream, Fn&& launch_fn) {
  auto run_code = [&](auto tag) {
    constexpr int kC = decltype(tag)::value;
    const size_t smem = moe_gemm_smem_for_code<kBM>(kC);
    if (smem > 48 * 1024 - 256) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          moe_grouped_gemm_code_var_kernel<kBM, kC>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem)));
    }
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_grouped_gemm_code_var_kernel<kBM, kC>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    launch_fn(moe_grouped_gemm_code_var_kernel<kBM, kC>, grid, smem, stream);
  };
  switch (code_id) {
    case kT2: run_code(std::integral_constant<int, kT2>{}); break;
    case kT2p5: run_code(std::integral_constant<int, kT2p5>{}); break;
    case kT3: run_code(std::integral_constant<int, kT3>{}); break;
    case kT3p5: run_code(std::integral_constant<int, kT3p5>{}); break;
    case kT4: run_code(std::integral_constant<int, kT4>{}); break;
    case kT5: run_code(std::integral_constant<int, kT5>{}); break;
    case kT6: run_code(std::integral_constant<int, kT6>{}); break;
    case kPlain8: run_code(std::integral_constant<int, kPlain8>{}); break;
    default:
      if (smem_fallback > 48 * 1024 - 256) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            moe_grouped_gemm_var_kernel<kBM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_fallback)));
      }
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          moe_grouped_gemm_var_kernel<kBM>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared));
      launch_fn(moe_grouped_gemm_var_kernel<kBM>, grid, smem_fallback, stream);
      break;
  }
}

"""

_RELU2_KERNEL_TAIL = r"""
// Fused tanh-clamped ReLU^2 + per-expert variable width I_e + per-expert R_in_w2 + A8 quant.
__global__ void moe_relu2_had_quant_kernel(
    const __nv_bfloat16* __restrict__ interm_w1,
    const int32_t* __restrict__ route_table,
    const int32_t* __restrict__ sorted_experts,
    const int64_t* __restrict__ expert_ptrs,
    const int64_t* __restrict__ expert_meta,
    int64_t I_max,
    float clamp_scale,
    float inv_clamp_scale,
    int8_t* __restrict__ a2_i8,
    float* __restrict__ amax2,
    int32_t* __restrict__ sum_a2) {
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  float* s_row = reinterpret_cast<float*>(dyn_smem);
  __shared__ float s_max[8];
  __shared__ int32_t s_sum[8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int total_rows = route_table[0];

  auto eval_relu2 = [&](float x) -> float {
    float v = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x * inv_clamp_scale)) : x;
    float r = fmaxf(0.0f, v);
    return r * r;
  };

  for (int r = blockIdx.x; r < total_rows; r += gridDim.x) {
    const int e = sorted_experts[r];
    const int64_t* meta_dn = expert_meta + (static_cast<int64_t>(e) * 2 + 1) * 6;
    const int64_t I_e = meta_dn[1];
    const int rot_in = static_cast<int>(meta_dn[3]);
    const uint32_t* sign_in =
        reinterpret_cast<const uint32_t*>(expert_ptrs[(static_cast<int64_t>(e) * 2 + 1) * 4 + 2]);

    const __nv_bfloat16* in_ptr = interm_w1 + static_cast<int64_t>(r) * I_max;

    float local_max = 0.0f;
    if (rot_in <= 128) {
      for (int64_t base = static_cast<int64_t>(warp) * 128; base < I_e; base += 8 * 128) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t col = base + lane + 32 * i;
          if (col < I_e) {
            const float act = eval_relu2(__bfloat162float(in_ptr[col]));
            v[i] = apply_sign_bit(act, sign_in, col);
          } else {
            v[i] = 0.0f;
          }
        }
        if (rot_in > 1) hadamard_le128_warp(v, lane, rot_in);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t col = base + lane + 32 * i;
          if (col < I_e) {
            s_row[col] = v[i];
            local_max = fmaxf(local_max, fabsf(v[i]));
          }
        }
      }
    } else {
      for (int64_t col = tid; col < I_e; col += 256) {
        const float act = eval_relu2(__bfloat162float(in_ptr[col]));
        s_row[col] = apply_sign_bit(act, sign_in, col);
      }
      __syncthreads();
      for (int64_t blk = 0; blk < I_e; blk += rot_in) {
        local_max = fmaxf(local_max, hadamard_cta_256_with_max(s_row + blk, rot_in, tid));
      }
    }

    const float row_amax = fmaxf(block_reduce_max_256(local_max, s_max, tid), 1e-8f);
    if (tid == 0) amax2[r] = row_amax;

    const float s = __fdiv_rn(127.0f, row_amax);
    int32_t local_sum = 0;
    int8_t* dst = a2_i8 + static_cast<int64_t>(r) * I_max;
    const int64_t I4 = I_e >> 2;
    int32_t* dst_i32 = reinterpret_cast<int32_t*>(dst);
    for (int64_t idx4 = tid; idx4 < I4; idx4 += 256) {
      const float4 fv = *reinterpret_cast<const float4*>(&s_row[idx4 << 2]);
      int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.x, s))));
      int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.y, s))));
      int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.z, s))));
      int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(fv.w, s))));
      local_sum += q0 + q1 + q2 + q3;
      const uint32_t packed =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
      dst_i32[idx4] = static_cast<int32_t>(packed);
    }
    const int32_t row_sum = block_reduce_sum_256(local_sum, s_sum, tid);
    if (tid == 0) sum_a2[r] = row_sum;
    __syncthreads();
  }
}

"""

_RELU2_HOST_BLOCK = r"""
int64_t fitq_moe_relu2_workspace_size(
    int64_t max_rows, int64_t hidden_size, int64_t max_intermediate_size,
    int64_t topk, int64_t local_experts) {
  TORCH_CHECK(max_rows >= 0 && hidden_size > 0 && max_intermediate_size > 0 &&
                  topk > 0 && local_experts > 0,
              "Invalid fitq_moe_relu2_workspace_size arguments");
  const int64_t A = checked_mul(max_rows, topk);
  const int64_t route_words = MoeRouteLayout::total_ints(A);
  const int64_t a1_words = (checked_mul(max_rows, hidden_size) + 15) / 16 * 4;
  const int64_t stat1_words = checked_mul((max_rows + 3) / 4 * 4, 2);
  const int64_t interm_words = (checked_mul(A, max_intermediate_size) * 2 + 15) / 16 * 4;
  const int64_t a2_words = (checked_mul(A, max_intermediate_size) + 15) / 16 * 4;
  const int64_t stat2_words = checked_mul((A + 3) / 4 * 4, 2);
  const int64_t down_words = (checked_mul(A, hidden_size) * 2 + 15) / 16 * 4;

  int64_t total = route_words;
  total = checked_add(total, a1_words);
  total = checked_add(total, stat1_words);
  total = checked_add(total, interm_words);
  total = checked_add(total, a2_words);
  total = checked_add(total, stat2_words);
  total = checked_add(total, down_words);
  return std::max<int64_t>(total, 16);
}

void fitq_moe_relu2_fused_cuda(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor expert_ptrs, torch::Tensor expert_meta,
    torch::Tensor expert_units, torch::Tensor expert_map,
    c10::optional<torch::Tensor> shared_w1_sign_in, int64_t shared_w1_rot_in,
    int64_t max_intermediate_size, double clamp_scale, torch::Tensor out,
    torch::Tensor workspace, int64_t w1_code_id, int64_t w2_code_id) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "x must be CUDA 2D [M, D]");
  check_cuda_tensor(x, x, at::kBFloat16, "x");
  const int64_t M = x.size(0);
  const int64_t D = x.size(1);
  const int64_t I_max = max_intermediate_size;
  TORCH_CHECK(D > 0 && D % 16 == 0, "D must be positive multiple of 16");
  TORCH_CHECK(I_max > 0 && I_max % 16 == 0 && I_max <= 16384,
              "max_intermediate_size must be positive multiple of 16 and <= 16384");
  TORCH_CHECK(is_power_of_two(shared_w1_rot_in) && shared_w1_rot_in <= 4096 &&
                  D % shared_w1_rot_in == 0,
              "Invalid shared_w1_rot_in");
  TORCH_CHECK(std::isfinite(clamp_scale) && clamp_scale >= 0.0,
              "clamp_scale must be finite and >= 0");
  const float cscale = static_cast<float>(clamp_scale);
  const float inv_cscale = (cscale > 0.0f) ? (1.0f / cscale) : 0.0f;

  check_integer_cuda(topk_ids, x, "topk_ids");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M, "topk_ids shape mismatch");
  const int64_t topk = topk_ids.size(1);
  TORCH_CHECK(topk > 0, "topk must be positive");

  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat ||
                  topk_weights.scalar_type() == at::kBFloat16,
              "topk_weights must be float32 or bfloat16");
  check_cuda_tensor(topk_weights, x, topk_weights.scalar_type(), "topk_weights");
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(), "topk_weights shape mismatch");

  check_cuda_tensor(expert_ptrs, x, at::kLong, "expert_ptrs");
  TORCH_CHECK(expert_ptrs.dim() == 3 && expert_ptrs.size(1) == 2 && expert_ptrs.size(2) == 4,
              "expert_ptrs must be [local_E, 2, 4] int64");
  const int64_t local_E = expert_ptrs.size(0);
  TORCH_CHECK(local_E > 0 && local_E <= 4096, "local_experts must be in 1..4096");

  check_cuda_tensor(expert_meta, x, at::kLong, "expert_meta");
  TORCH_CHECK(expert_meta.dim() == 3 && expert_meta.size(0) == local_E &&
                  expert_meta.size(1) == 2 && expert_meta.size(2) == 6,
              "expert_meta must be [local_E, 2, 6] int64");

  check_cuda_tensor(expert_units, x, at::kFloat, "expert_units");
  TORCH_CHECK(expert_units.dim() == 2 && expert_units.size(0) == local_E &&
                  expert_units.size(1) == 2,
              "expert_units must be [local_E, 2] float32");

  check_integer_cuda(expert_map, x, "expert_map");
  TORCH_CHECK(expert_map.dim() == 1 && expert_map.size(0) > 0, "expert_map must be 1D");
  const int64_t global_E = expert_map.size(0);

  check_cuda_tensor(out, x, at::kBFloat16, "out");
  TORCH_CHECK(out.sizes() == x.sizes(), "out shape must match x");
  TORCH_CHECK(workspace.is_cuda() && workspace.device() == x.device() && workspace.is_contiguous(),
              "workspace must be contiguous CUDA tensor");
  const int64_t req_words = fitq_moe_relu2_workspace_size(M, D, I_max, topk, local_E);
  const int64_t ws_bytes = workspace.numel() * static_cast<int64_t>(workspace.element_size());
  TORCH_CHECK(ws_bytes >= req_words * 4, "workspace too small for fitq_moe_relu2_fused");

  check_mutations(out, workspace,
                  {&x, &topk_ids, &topk_weights, &expert_ptrs, &expert_meta, &expert_units, &expert_map});

  if (M == 0) return;

  const c10::cuda::CUDAGuard device_guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int64_t A = M * topk;
  uint8_t* base = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const int64_t route_bytes = MoeRouteLayout::total_ints(A) * 4;
  const int64_t a1_bytes = ((M * D + 15) / 16) * 16;
  const int64_t stat1_bytes = ((M + 3) / 4) * 16;
  const int64_t interm_bytes = ((A * I_max * 2 + 15) / 16) * 16;
  const int64_t a2_bytes = ((A * I_max + 15) / 16) * 16;
  const int64_t stat2_bytes = ((A + 3) / 4) * 16;

  int32_t* route_table = reinterpret_cast<int32_t*>(base);
  uint8_t* ptr_a1 = base + route_bytes;
  uint8_t* ptr_amax1 = ptr_a1 + a1_bytes;
  uint8_t* ptr_sum1 = ptr_amax1 + stat1_bytes;
  __nv_bfloat16* interm_w1 = reinterpret_cast<__nv_bfloat16*>(ptr_sum1 + stat1_bytes);
  int8_t* a2_i8 = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(interm_w1) + interm_bytes);
  float* amax2 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a2_i8) + a2_bytes);
  int32_t* sum_a2 = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(amax2) + stat2_bytes);
  __nv_bfloat16* down_out = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(sum_a2) + stat2_bytes);

  const int32_t* sorted_assign_ids = route_table + MoeRouteLayout::sorted_offset();
  const int32_t* sorted_experts = route_table + MoeRouteLayout::sorted_experts_offset(A);
  const int32_t* assign_to_sorted = route_table + MoeRouteLayout::assign_to_sorted_offset(A);
  const int4* tile_table = reinterpret_cast<const int4*>(route_table + MoeRouteLayout::tiles_offset(A));

  const int w1_cid = static_cast<int>(w1_code_id);
  const int w2_cid = static_cast<int>(w2_code_id);
  const bool use_t3_smallm = (w1_cid == kT3 && w2_cid == kT3 && A <= 384);
  const int block_rows = use_t3_smallm
                             ? 8
                             : ((A <= 20 * local_E) ? 16 : ((A <= 48 * local_E) ? 32 : ((A <= 80 * local_E) ? 64 : 128)));

  const size_t route_smem = static_cast<size_t>(3 * local_E + 1) * sizeof(int);
  if (route_smem > 48 * 1024 - 256) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(route_smem)));
  }
  moe_route_kernel<<<1, 512, route_smem, stream>>>(
      topk_ids.data_ptr(), topk_ids.scalar_type() == at::kLong,
      expert_map.data_ptr(), expert_map.scalar_type() == at::kLong,
      A, global_E, static_cast<int>(local_E), block_rows, route_table, A);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor a1_t = torch::from_blob(ptr_a1, {M, D}, x.options().dtype(at::kChar));
  torch::Tensor amax1_t = torch::from_blob(ptr_amax1, {M}, x.options().dtype(at::kFloat));
  torch::Tensor sum1_t = torch::from_blob(ptr_sum1, {M}, x.options().dtype(at::kInt));
  fitq_had_quant_cuda(x, shared_w1_rot_in, shared_w1_sign_in, a1_t, amax1_t, sum1_t);

  const int8_t* a1_ptr = reinterpret_cast<const int8_t*>(ptr_a1);
  const float* amax1_ptr = reinterpret_cast<const float*>(ptr_amax1);
  const int32_t* sum1_ptr = reinterpret_cast<const int32_t*>(ptr_sum1);

  const int64_t max_tiles = (block_rows <= 8) ? A : std::min<int64_t>(A, local_E + A / block_rows);
  const unsigned int tile_grid_y = static_cast<unsigned int>(std::min<int64_t>(max_tiles, 4096));
  const dim3 w1_grid(static_cast<unsigned int>((I_max + kMoeBN - 1) / kMoeBN), tile_grid_y);
  const dim3 w2_grid(static_cast<unsigned int>((D + kMoeBN - 1) / kMoeBN), tile_grid_y);

  constexpr size_t smem16 =
      std::max<size_t>(kMoeStages * (16 * kMoeAStride + kMoeBN * kMoeAStride),
                       16 * kMoeOutStride * sizeof(float));
  constexpr size_t smem32 =
      std::max<size_t>(kMoeStages * (32 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));
  constexpr size_t smem64 =
      std::max<size_t>(kMoeStages * (64 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));
  constexpr size_t smem128 =
      std::max<size_t>(kMoeStages * (128 * kMoeAStride + kMoeBN * kMoeAStride),
                       32 * kMoeOutStride * sizeof(float));

  // Stage 0: w1 [D -> I_e], a_stride = D, out_stride = I_max
  if (block_rows == 8) {
    moe_smallm_n128_t3_var_kernel<<<w1_grid, 128, 0, stream>>>(
        a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
        expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
        expert_units.data_ptr<float>(), 0, I_max, D, I_max, topk, true, interm_w1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 16) {
    dispatch_moe_gemm_var_code<16>(
        w1_cid, w1_grid, smem16, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, I_max, D, I_max, topk, true, interm_w1);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 32) {
    dispatch_moe_gemm_var_code<32>(
        w1_cid, w1_grid, smem32, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, I_max, D, I_max, topk, true, interm_w1);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 64) {
    dispatch_moe_gemm_var_code<64>(
        w1_cid, w1_grid, smem64, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, I_max, D, I_max, topk, true, interm_w1);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    dispatch_moe_gemm_var_code<128>(
        w1_cid, w1_grid, smem128, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a1_ptr, amax1_ptr, sum1_ptr, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 0, I_max, D, I_max, topk, true, interm_w1);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Activation + per-expert I_e Hadamard + A8 quant
  const size_t act_smem = static_cast<size_t>(std::max<int64_t>(I_max, 256)) * sizeof(float);
  if (act_smem > 48 * 1024 - 256) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        moe_relu2_had_quant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(act_smem)));
  }
  moe_relu2_had_quant_kernel<<<launch_blocks(A, 512), 256, act_smem, stream>>>(
      interm_w1, route_table, sorted_experts, expert_ptrs.data_ptr<int64_t>(),
      expert_meta.data_ptr<int64_t>(), I_max, cscale, inv_cscale, a2_i8, amax2, sum_a2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Stage 1: w2 [I_e -> D], a_stride = I_max, out_stride = D
  if (block_rows == 8) {
    moe_smallm_n128_t3_var_kernel<<<w2_grid, 128, 0, stream>>>(
        a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
        expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
        expert_units.data_ptr<float>(), 1, D, I_max, D, topk, false, down_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 16) {
    dispatch_moe_gemm_var_code<16>(
        w2_cid, w2_grid, smem16, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, D, I_max, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 32) {
    dispatch_moe_gemm_var_code<32>(
        w2_cid, w2_grid, smem32, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 128, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, D, I_max, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (block_rows == 64) {
    dispatch_moe_gemm_var_code<64>(
        w2_cid, w2_grid, smem64, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, D, I_max, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    dispatch_moe_gemm_var_code<128>(
        w2_cid, w2_grid, smem128, stream, [&](auto kernel, dim3 g, size_t sm, cudaStream_t s) {
          kernel<<<g, 256, sm, s>>>(
              a2_i8, amax2, sum_a2, route_table, sorted_assign_ids, tile_table,
              expert_ptrs.data_ptr<int64_t>(), expert_meta.data_ptr<int64_t>(),
              expert_units.data_ptr<float>(), 1, D, I_max, D, topk, false, down_out);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (topk_weights.scalar_type() == at::kFloat) {
    moe_combine_kernel<float><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        down_out, topk_weights.data_ptr<float>(), assign_to_sorted, M, D, topk,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  } else {
    moe_combine_kernel<__nv_bfloat16><<<static_cast<unsigned int>(M), 256, 0, stream>>>(
        down_out, reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr<at::BFloat16>()),
        assign_to_sorted, M, D, topk,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def patch_moe_fused_cu(csrc_dir: Path) -> None:
    p = csrc_dir / "moe_fused.cu"
    src = _load_orig(p)

    # 1. Add defaulted a_row_stride / out_row_stride to moe_gemm_tile_impl
    src = _replace_once(
        src,
        """__device__ __forceinline__ void moe_gemm_tile_impl(
    unsigned char* smem,
    const int64_t* s_row_idx,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int rot_out,
    int64_t K_dim,
    int64_t N_dim,
    int64_t n0,
    int row_start,
    int row_count,
    __nv_bfloat16* __restrict__ out) {""",
        """__device__ __forceinline__ void moe_gemm_tile_impl(
    unsigned char* smem,
    const int64_t* s_row_idx,
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int rot_out,
    int64_t K_dim,
    int64_t N_dim,
    int64_t n0,
    int row_start,
    int row_count,
    __nv_bfloat16* __restrict__ out,
    int64_t a_row_stride = -1,
    int64_t out_row_stride = -1) {
  const int64_t a_str = (a_row_stride > 0) ? a_row_stride : K_dim;
  const int64_t out_str = (out_row_stride > 0) ? out_row_stride : N_dim;""",
        "moe_fused.cu:gemm_tile_sig",
    )

    src = _replace_once(
        src,
        """      const bool valid = (r < row_count) && (k0 + c16 < K_dim);
      const void* src = valid ? (a_i8 + s_row_idx[r] * K_dim + k0 + c16) : nullptr;
      cp_async16_m(smem_u32_m(dstA + r * kMoeAStride + c16), src, valid);
    }

    if constexpr (kCodeId == kPlain8) {""",
        """      const bool valid = (r < row_count) && (k0 + c16 < K_dim);
      const void* src = valid ? (a_i8 + s_row_idx[r] * a_str + k0 + c16) : nullptr;
      cp_async16_m(smem_u32_m(dstA + r * kMoeAStride + c16), src, valid);
    }

    if constexpr (kCodeId == kPlain8) {""",
        "moe_fused.cu:gemm_tile_astride",
    )

    src = _replace_once(
        src,
        """    epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
        s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, tid, kWarps);
    __syncthreads();
  } else {""",
        """    epilogue_rot_out_and_store_strided<__nv_bfloat16, kMoeOutStride>(
        s_out, row_count, static_cast<int>(n0), static_cast<int>(N_dim),
        rot_out, out_signs, out, row_start, out_str, tid, kWarps);
    __syncthreads();
  } else {""",
        "moe_fused.cu:gemm_tile_out1",
    )

    src = _replace_once(
        src,
        """        epilogue_rot_out_and_store<__nv_bfloat16, kMoeOutStride>(
            s_out, valid_half, static_cast<int>(n0), static_cast<int>(N_dim),
            rot_out, out_signs, out, row_start + half_r, tid, kWarps);
        __syncthreads();
      }
    }
  }
}""",
        """        epilogue_rot_out_and_store_strided<__nv_bfloat16, kMoeOutStride>(
            s_out, valid_half, static_cast<int>(n0), static_cast<int>(N_dim),
            rot_out, out_signs, out, row_start + half_r, out_str, tid, kWarps);
        __syncthreads();
      }
    }
  }
}""",
        "moe_fused.cu:gemm_tile_out2",
    )

    # 2. Insert variable-width ReLU^2 kernels before closing anonymous namespace,
    #    and dispatch/host entry points right before fitq_moe_fused_cuda (after moe_gemm_smem_for_code).
    src = _replace_once(
        src,
        "}  // namespace\n\nint64_t fitq_moe_workspace_size(",
        _RELU2_CUDA_BLOCK + "\n" + _RELU2_KERNEL_TAIL + "\n}  // namespace\n\nint64_t fitq_moe_workspace_size(",
        "moe_fused.cu:insert_relu2_kernels",
    )
    src = _replace_once(
        src,
        "void fitq_moe_fused_cuda(",
        _RELU2_DISPATCH_AND_HOST_BLOCK + "\n" + _RELU2_HOST_BLOCK + "\nvoid fitq_moe_fused_cuda(",
        "moe_fused.cu:insert_relu2_host",
    )

    _atomic_write(p, src)
    print(f"[PATCH OK] {p}")


def build_extension(
    csrc_dir: Path,
    out_so: Path,
    arch: str = "8.0",
    max_jobs: int | None = None,
) -> None:
    shim_dir = csrc_dir / "shim_inc"
    (shim_dir / "bits").mkdir(parents=True, exist_ok=True)
    (shim_dir / "bits" / "mathcalls.h").write_text(
        """#ifdef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#endif
#define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
#include_next <bits/mathcalls.h>
""",
        encoding="utf-8",
    )
    sources = [
        "module.cpp",
        "engram_fetch.cpp",
        "dequant.cu",
        "gemm_a8.cu",
        "gemv_a8.cu",
        "had_quant.cu",
        "lookup.cu",
        "moe_fused.cu",
    ]
    (csrc_dir / "setup.py").write_text(
        f"""import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sources = {sources!r}
nvcc_flags = ["-O3", "-std=c++20", "--use_fast_math", "-lineinfo", "-I{shim_dir}"]
if os.environ.get("FITQ_ALLOW_UNSUPPORTED_COMPILER", "1") == "1":
    nvcc_flags.append("-allow-unsupported-compiler")

setup(
    name="_fitq_C",
    ext_modules=[
        CUDAExtension(
            name="_fitq_C",
            sources=sources,
            extra_compile_args={{
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": nvcc_flags,
            }},
        )
    ],
    cmdclass={{"build_ext": BuildExtension.with_options(use_ninja=True)}},
)
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = arch
    cuda_home = env.get("CUDA_HOME", "/usr/local/cuda")
    env["CUDA_HOME"] = cuda_home
    env["PATH"] = f"{cuda_home}/bin:{env.get('PATH', '')}"
    jobs = max_jobs if max_jobs is not None else min(os.cpu_count() or 4, 8)
    env["MAX_JOBS"] = str(max(1, jobs))
    env["CUDA_VISIBLE_DEVICES"] = ""

    t0 = time.time()
    print(f"[BUILD] Compiling _fitq_C (arch={arch}, MAX_JOBS={env['MAX_JOBS']})...", flush=True)
    res = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=str(csrc_dir),
        env=env,
    )
    dt = time.time() - t0
    if res.returncode != 0:
        raise SystemExit(f"[BUILD] FAILED rc={res.returncode} after {dt:.1f}s")
    sos = sorted(csrc_dir.glob("_fitq_C*.so"))
    if not sos:
        raise SystemExit("[BUILD] No _fitq_C*.so produced")
    out_so.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sos[0], out_so)
    print(f"[BUILD] SUCCESS in {dt:.1f}s -> {out_so} ({out_so.stat().st_size:,} B)", flush=True)


def main() -> None:
    import argparse
    import tempfile

    ap = argparse.ArgumentParser(
        description="Patch fitq_csrc with ML5 Clamped-ReLU^2 variable-width MoE kernels and compile _fitq_C.so."
    )
    ap.add_argument("--src", required=True, help="Directory containing fitq_csrc (*.cu, *.cuh, *.cpp, ops.h)")
    ap.add_argument("--out", default="", help="Output path for compiled _fitq_C.so (required unless --patch-only)")
    ap.add_argument("--arch", default=os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0"), help="TORCH_CUDA_ARCH_LIST (default: 8.0)")
    ap.add_argument("--max-jobs", type=int, default=int(os.environ.get("MAX_JOBS", "4")))
    ap.add_argument("--in-place", action="store_true", help="Patch --src in place instead of a temporary copy")
    ap.add_argument("--patch-only", action="store_true", help="Apply patches to --src in place without compiling")
    args = ap.parse_args()

    src_dir = Path(args.src).resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"ERROR: --src directory not found: {src_dir}")

    if args.patch_only or args.in_place:
        patch_ops_h(src_dir)
        patch_module_cpp(src_dir)
        patch_moe_fused_cu(src_dir)
        if not args.patch_only:
            if not args.out:
                raise SystemExit("ERROR: --out is required unless --patch-only is set")
            build_extension(src_dir, Path(args.out).resolve(), arch=args.arch, max_jobs=args.max_jobs)
        return

    if not args.out:
        raise SystemExit("ERROR: --out is required unless --patch-only is set")

    with tempfile.TemporaryDirectory(prefix="ml5_fitq_c_build_") as tmp:
        work = Path(tmp)
        for item in src_dir.iterdir():
            if item.is_file() and item.suffix in {".cu", ".cuh", ".cpp", ".h", ".hpp"}:
                shutil.copy2(item, work / item.name)
        patch_ops_h(work)
        patch_module_cpp(work)
        patch_moe_fused_cu(work)
        build_extension(work, Path(args.out).resolve(), arch=args.arch, max_jobs=args.max_jobs)


if __name__ == "__main__":
    main()
