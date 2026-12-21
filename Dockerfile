# SPDX-License-Identifier: Apache-2.0
# Mistral 5 (NemoChonk Nano 95B & Flash 422B) SM80 + FITQ 1.0 (t3) vLLM Recipe
#
# Verified target: 2x 80 GiB NVIDIA Ampere (sm_80, e.g. CMP 170HX / A100) at TP=2.
#
# Option A — Build from scratch on CUDA 13.2 devel base (compiles Mistral's vLLM fork for sm_80):
#   docker build -t vllm-ml5-fitq:sm80 .
#
# Option B — Layer on top of a prebuilt Mistral5-NemoChonk-Preview vLLM image:
#   docker build --build-arg PREBUILT_VLLM_IMAGE=your-ml5-vllm:latest \
#     --target prebuilt -t vllm-ml5-fitq:sm80 .
#
# Optional: compile _fitq_C.so (with Clamped-ReLU^2 variable-width I_e MoE support) at build time
# by supplying a local fitq_csrc/ directory in the build context:
#   docker build --build-arg BUILD_FITQ_EXT=1 \
#     --build-context fitq_csrc=/path/to/fitq_csrc \
#     -t vllm-ml5-fitq:sm80 .
# Otherwise, mount a prebuilt _fitq_C.so at runtime via -e VLLM_ML5_FITQ_EXT=/opt/ext/_fitq_C.so.

ARG CUDA_BASE_IMAGE=nvidia/cuda:13.2.0-devel-ubuntu24.04
ARG MISTRAL_VLLM_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG MISTRAL_VLLM_REF=16916ca
ARG TORCH_CUDA_ARCH_LIST=8.0
ARG MAX_JOBS=8

FROM ${CUDA_BASE_IMAGE} AS builder

ARG MISTRAL_VLLM_REPO
ARG MISTRAL_VLLM_REF
ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential ninja-build cmake \
      python3.12 python3.12-dev python3.12-venv python3-pip \
      libnuma-dev pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip uv \
 && git clone --depth 1 "${MISTRAL_VLLM_REPO}" /opt/src/Mistral5-NemoChonk-Preview \
 && cd /opt/src/Mistral5-NemoChonk-Preview \
 && git fetch --depth 1 origin "${MISTRAL_VLLM_REF}" \
 && git checkout "${MISTRAL_VLLM_REF}" \
 && uv pip install --no-cache -r requirements/build/cuda.txt \
 && uv pip install --no-cache -e . --no-build-isolation

WORKDIR /opt/vllm-ml5-fitq
COPY patches/ /opt/vllm-ml5-fitq/patches/
COPY scripts/ /opt/vllm-ml5-fitq/scripts/
COPY serve.sh /opt/vllm-ml5-fitq/serve.sh
COPY LICENSE NOTICE /opt/vllm-ml5-fitq/

RUN chmod +x /opt/vllm-ml5-fitq/patches/setup-patches.sh \
             /opt/vllm-ml5-fitq/serve.sh \
 && PYTHON_BIN=/opt/venv/bin/python /opt/vllm-ml5-fitq/patches/setup-patches.sh

# Optional build-time compilation of _fitq_C.so (patched for ML5 Clamped-ReLU^2 variable-width I_e)
ARG BUILD_FITQ_EXT=0
RUN --mount=type=bind,source=.,target=/tmp/ctx \
    if [ "${BUILD_FITQ_EXT}" = "1" ]; then \
      if [ ! -d /tmp/ctx/fitq_csrc ]; then \
        echo "ERROR: BUILD_FITQ_EXT=1 requires fitq_csrc/ in build context" >&2; \
        exit 1; \
      fi; \
      VLLM_ROOT="$(/opt/venv/bin/python -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)')"; \
      /opt/venv/bin/python /opt/vllm-ml5-fitq/scripts/patch_fitq_csrc_relu2.py \
        --src /tmp/ctx/fitq_csrc \
        --out "${VLLM_ROOT}/models/mistral/mistral_large5/nvidia/_fitq_C.so" \
        --arch "${TORCH_CUDA_ARCH_LIST}" \
        --max-jobs "${MAX_JOBS}"; \
    fi

# Recommended SM80 defaults for NemoChonk-Flash-422B FITQ-t3 on 2x 80 GiB
ENV VLLM_ML5_SM80_DENSE_FP8=marlin \
    VLLM_ML5_FITQ_WS_MAX_ROWS=512

ENTRYPOINT ["/opt/vllm-ml5-fitq/serve.sh"]
