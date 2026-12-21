#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch Mistral 5 (NemoChonk-Flash-422B or NemoChonk-Nano-95B) FITQ-t3 on SM80 GPUs.
#
# Verified default profile: NemoChonk-Flash-422B-A24B-Preview(-abliterated)-FITQ-t3
# on 2x 80 GiB NVIDIA Ampere (sm_80, TP=2) with MTP k=3 + fp8_ds_mla KV + 16 GiB Native CPU KV Offload.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the local standalone FITQ-t3 checkpoint directory}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistral-5-flash-fitq}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_ds_mla}"
# Explicit GPU KV reservation (bytes). 2400000000 (~2.24 GiB = ~204K KV tokens on Flash TP=2).
# Set KV_CACHE_MEMORY_BYTES="" to use --gpu-memory-utilization auto-profiling instead.
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-2400000000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.98}"
# Native vLLM CPU KV Offload (GiB in host RAM / /dev/shm). 16 GiB adds ~825K offloaded tokens.
# Set 0 to disable.
KV_OFFLOAD_GIB="${KV_OFFLOAD_GIB:-16}"
ENABLE_MTP="${ENABLE_MTP:-1}"
MTP_TOKENS="${MTP_TOKENS:-3}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"

export VLLM_ML5_SM80_DENSE_FP8="${VLLM_ML5_SM80_DENSE_FP8:-marlin}"
export VLLM_ML5_FITQ_WS_MAX_ROWS="${VLLM_ML5_FITQ_WS_MAX_ROWS:-512}"

# Note: Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on tight 2x 80 GiB Flash setups;
# it can cause ~2.3 GiB reserved-fragmentation OOM during MTP weight load.

ARGS=(
  serve "$MODEL_DIR"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --tokenizer-mode mistral
  --config-format mistral
  --load-format mistral
  --tensor-parallel-size "$TP_SIZE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --no-enable-extensible-kv-cache
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
  --trust-remote-code
  --reasoning-config '{"reasoning_start_str": "[THINK]", "reasoning_end_str": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n[/THINK]\n\n"}'
)

if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
fi

if [[ -n "$KV_CACHE_MEMORY_BYTES" ]]; then
  ARGS+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
else
  ARGS+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
fi

if [[ "$KV_OFFLOAD_GIB" != "0" ]]; then
  ARGS+=(--kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_GIB")
fi

if [[ "$ENABLE_MTP" == "1" ]]; then
  ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi

exec vllm "${ARGS[@]}" "$@"
