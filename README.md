# vllm-ml5-fitq

Idempotent **Mistral 5 (`NemoChonk`) vLLM SM80 patches**, **FITQ 1.0 (`t3`, 3.0 bpw) Clamped-ReLU² variable-width MoE runtime**, quantization/packing scripts, and Docker recipe for serving **`NemoChonk-Flash-422B-A24B-Preview` (`FITQ-t3`)** and **`NemoChonk-Nano-95B-A7B-Preview`** on **`2× 80 GiB` NVIDIA Ampere (`sm_80`)** GPUs.

> **Hardware verification scope:** Verified end-to-end on **`2× NVIDIA CMP 170HX 80 GiB` (`sm_80`, `TP=2`, PCIe Gen4 ×8)** against [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) (commit `16916ca`, PyTorch `2.14.0+cu132`, Triton `3.8.0`, `mistral-common 2.0.0rc1`). `A100 80 GiB` (`sm_80`) shares the same Ampere compute architecture; Hopper (`sm_90`), Blackwell (`sm_100`), and other TP layouts are not yet hardware-verified with these patches.

---

## Companion Checkpoints

- **Abliterated Flash-422B FITQ-t3:** [`Modcall/NemoChonk-Flash-422B-A24B-Preview-abliterated-FITQ-t3`](https://huggingface.co/Modcall/NemoChonk-Flash-422B-A24B-Preview-abliterated-FITQ-t3)
- **Stock Flash-422B FITQ-t3:** [`Modcall/NemoChonk-Flash-422B-A24B-Preview-FITQ-t3`](https://huggingface.co/Modcall/NemoChonk-Flash-422B-A24B-Preview-FITQ-t3)
- **Stock Nano-95B FITQ-t3:** [`Modcall/NemoChonk-Nano-95B-A7B-Preview-FITQ-t3`](https://huggingface.co/Modcall/NemoChonk-Nano-95B-A7B-Preview-FITQ-t3)

---

## What the Patches Add (`patches/apply_patches.py`)

Applies **10 anchored, idempotent patches** (saving `.orig` backups and AST-validating every modified file) plus 3 new runtime modules (`ampere_indexer.py`, `ml5_marlin_mxfp8.py`, `ml5_fitq_moe.py`):

1. **SM80 Capability & Quant Override (`#1`)** — Relaxes `get_min_capability()` from `90` to `80`, redirects packed-MXFP4 checkpoints to BF16 trunk on SM80, and dispatches `RoutedExperts` to FITQ-t3 (when `fitq_t3/manifest.json` is present) or Humming W4A16 MXFP4.
2. **SM80 Config Defaults (`#2`)** — Sets SM80 defaults (`moe_backend="humming"`, `dsa_fp8_indexer=False`, BF16 indexer K-cache) across both target and MTP draft models.
3. **Pure-BF16 Ampere DSA Indexer (`#3`, `ampere_indexer.py`)** — SM80 BF16 Tensor Core Triton ragged prefill & paged decode MQA logits + `ampere.topk.decode_topk` (zero FP8 hardware requirement).
4. **MLA Indexer DeepGEMM Guard (`#4`)** — Guards DeepGEMM calls with `is_deep_gemm_supported()` and flattens multi-token MTP decode (`next_n > 1`) into 1-to-1 decode rows on SM80.
5. **Sparse-MQA SM80 Support (`#5`)** — Enables `MistralSparseMQABackend` on `sm_80`.
6. **Mistral `[THINK]` / `[/THINK]` Special-Token Lookup (`#6`)** — Resolves Tekken v15 special tokens (`34` / `35`) cleanly via `convert_tokens_to_ids` instead of splitting into ASCII pieces.
7. **Software E4M3FN `fp8_ds_mla` KV Cache on SM80 (`#7`)** — Bit-exact Triton software E4M3FN pack/unpack (`write_fp8_rows`, `triton_sparse_mqa_fp8_fwd`, `triton_sparse_mqa_fp8_gather_bf16`) without `tl.float8e4nv`, cutting Sparse-MQA KV cache VRAM in half on Ampere.
8. **Opt-in Marlin W8A16 MXFP8 Dense Compression (`#8`, `ml5_marlin_mxfp8.py`)** — `VLLM_ML5_SM80_DENSE_FP8=marlin` quantizes eligible dense linears (including `ReplicatedLinear` latent `routed_expert_{down,up}_proj`) to Marlin W8A16 MXFP8 while strictly preserving `embed_tokens`, `lm_head`, vision tower, router `gate`, DSA `indexer`, `conv1d`, `w_decay_beta`, and all norms in BF16.
9. **FITQ 1.0 (`t3`) Clamped-ReLU² Variable-Width MoE (`#9`, `ml5_fitq_moe.py`)** — Auto-loads `<model>/fitq_t3/manifest.json` (or `VLLM_ML5_FITQ_DIR`), supports lossless per-expert variable intermediate width `I_e` (dead-neuron removal `w2 == 0` aligned to `tp_size × rot_mid`), exact `TP ∈ {1, 2, 4}` tile slicing, shared GPU workspace (`VLLM_ML5_FITQ_WS_MAX_ROWS`), zero host sync, and CUDA-Graph bit-exact execution via `_fitq_C.fitq_moe_relu2_fused`.
10. **MTP Load-Peak Fix (`#10`)** — Skips throwaway `VocabParallelEmbedding` / `ParallelLMHead` allocations during `MistralLarge5MTP` init (immediately aliased from target by `load_eagle_model`), removing a `~2.75 GiB/GPU` load-time VRAM spike on Flash-422B.

---

## Native Extension Requirement (`_fitq_C.so`)

FITQ `t3` MoE layers dispatch to the native PyTorch CUDA extension `_fitq_C.so` patched with 2-matrix Clamped-ReLU² variable-width (`I_e`) kernels (`torch.ops._fitq_C.fitq_moe_relu2_fused` and `fitq_moe_relu2_workspace_size`).

**`_fitq_C.so` and upstream `fitq_csrc/` sources are intentionally NOT vendored in this repository** to keep this repository 100% clean Apache-2.0. Supply `_fitq_C.so` in one of two ways:

1. **Build from a locally obtained `fitq_csrc/` tree** (using `scripts/patch_fitq_csrc_relu2.py`):
   ```bash
   python3 scripts/patch_fitq_csrc_relu2.py \
     --src /path/to/fitq_csrc \
     --out /path/to/_fitq_C.so \
     --arch 8.0 \
     --max-jobs 8
   ```
   Or at Docker build time:
   ```bash
   docker build \
     --build-arg BUILD_FITQ_EXT=1 \
     --build-arg TORCH_CUDA_ARCH_LIST=8.0 \
     --build-context fitq_csrc=/path/to/fitq_csrc \
     -t vllm-ml5-fitq:sm80 .
   ```
2. **Runtime mount:** Mount a prebuilt `_fitq_C.so` matching your container's PyTorch/CUDA ABI and set:
   ```bash
   -e VLLM_ML5_FITQ_EXT=/opt/ext/_fitq_C.so
   ```

---

## Quick Start (Docker)

### 1. Download a Standalone FITQ-t3 Checkpoint

```bash
MODEL_DIR=./NemoChonk-Flash-422B-A24B-Preview-abliterated-FITQ-t3
hf download Modcall/NemoChonk-Flash-422B-A24B-Preview-abliterated-FITQ-t3 --local-dir "$MODEL_DIR"
```

### 2. Build the Image

```bash
docker build -t vllm-ml5-fitq:sm80 .
```

### 3. Serve Flash-422B on `2× 80 GiB` SM80 (`TP=2`, MTP `k=3`, `fp8_ds_mla` KV + 16 GiB Native CPU KV Offload)

```bash
docker run --rm --gpus '"device=0,1"' \
  --ipc=host --shm-size=20g \
  -p 8000:8000 \
  -v "$(realpath "$MODEL_DIR"):/models/ml5-flash-fitq:ro" \
  -v /path/to/_fitq_C.so:/opt/ext/_fitq_C.so:ro \
  -e MODEL_DIR=/models/ml5-flash-fitq \
  -e VLLM_ML5_FITQ_EXT=/opt/ext/_fitq_C.so \
  -e KV_CACHE_MEMORY_BYTES=2400000000 \
  -e KV_OFFLOAD_GIB=16 \
  -e ENABLE_MTP=1 \
  vllm-ml5-fitq:sm80
```

> **Important `2× 80 GiB` tips:**
> - Pass `--no-enable-extensible-kv-cache` (already set by `serve.sh`). Mistral's default `extensible_kv_cache` withholds `~3.14 GiB` for warmup growth and leaves 0 KV blocks on tight 80 GiB cards.
> - **Do NOT** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — it causes a `~2.3 GiB` reserved-fragmentation OOM during MTP load.
> - Keep Mamba/GDP SSM cache in default `float32` (switching `--mamba-ssm-cache-dtype bfloat16` induces severe recurrent drift by 12K tokens).
> - With `KV_CACHE_MEMORY_BYTES=2400000000` (`2.24 GiB`, `~204K` GPU KV tokens) + `KV_OFFLOAD_GIB=16` (`~825K` host-RAM offloaded tokens), `6` concurrent agents peaking at `535K` combined tokens (`2.63×` GPU KV) run with `0` preemptions and `91.5%` prefix cache hit rate.

---

## Standalone Venv Install (Without Docker)

```bash
# 1. Build Mistral5-NemoChonk-Preview vLLM fork for sm_80
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview && git checkout 16916ca
export TORCH_CUDA_ARCH_LIST="8.0"
pip install -r requirements/build/cuda.txt
pip install -e . --no-build-isolation

# 2. Apply all 10 SM80/FITQ/Marlin/MTP patches + run CPU unit tests
ENV_DIR=/path/to/your_venv ./patches/setup-patches.sh

# 3. Build _fitq_C.so with Clamped-ReLU^2 variable-width kernels
/path/to/your_venv/bin/python scripts/patch_fitq_csrc_relu2.py \
  --src /path/to/fitq_csrc \
  --out /path/to/Mistral5-NemoChonk-Preview/vllm/models/mistral/mistral_large5/nvidia/_fitq_C.so \
  --arch 8.0
```

---

## Reproducibility Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `scripts/patch_fitq_csrc_relu2.py` | Patches upstream `fitq_csrc/` with 2-matrix Clamped-ReLU² variable-width (`I_e`) kernels and compiles `_fitq_C.so`. |
| `scripts/build_ml5_delta_overlay.py` | Downloads only the 64 changed BF16 tensors (`3.271 GiB`) via HTTP `Range:` requests and constructs a symlinked abliterated overlay without duplicating the 241 GiB stock shards. |
| `scripts/stream_capture_ml5.py` | Single-GPU streaming Stage 0 activation capture (`131K` tokens) and exact BF16+MXFP4 reference logit capture. |
| `scripts/encode_ml5_fitq.py` | Stage 1 FITQ 1.0 (`t3`) routed-expert encoder with lossless `w2 == 0` dead-neuron removal (`align=128`) and sequential post-`W1_q` `w2` Hessian. |
| `scripts/pack_ml5_fitq_hf.py` | Packs non-MoE BF16 shards + `fitq_t3/` + `LICENSE.md` + `NOTICE` into a standalone Hugging Face checkpoint directory. |

---

## Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `VLLM_ML5_SM80_DENSE_FP8` | `marlin` (in Docker) / `bf16` (in code) | `marlin`: Marlin W8A16 MXFP8 on eligible dense linears (including `routed_expert_{down,up}_proj`), BF16 on embeddings/head/router/indexer/norms. |
| `VLLM_ML5_FITQ_EXT` | *(sibling `_fitq_C.so`)* | Explicit path to compiled `_fitq_C.so`. |
| `VLLM_ML5_FITQ_DIR` | *(auto-detected `<model>/fitq_t3`)* | Optional external override directory containing `manifest.json` + `layer_*.bin`. |
| `VLLM_ML5_FITQ_WS_MAX_ROWS` | `512` (in Docker) | Max token rows per fused MoE workspace tile chunk (reduces shared scratch VRAM on tight 80 GiB setups). |
| `KV_CACHE_MEMORY_BYTES` | `2400000000` (in `serve.sh`) | Explicit per-GPU KV cache reservation in bytes (`2.24 GiB` ≈ `204K` tokens on Flash TP=2). |
| `KV_OFFLOAD_GIB` | `16` (in `serve.sh`) | Native vLLM `CPUOffloadingSpec` host RAM KV offload size in GiB (`0` disables). |
| `ENABLE_MTP` | `1` (in `serve.sh`) | Enables bundled 3-token MTP speculative decoding (`MTP_TOKENS=3`). |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
