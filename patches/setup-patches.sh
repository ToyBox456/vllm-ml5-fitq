#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Apply Mistral 5 (NemoChonk) SM80 + FITQ 1.0 (t3) patches to a Mistral5-NemoChonk-Preview
# vLLM Python environment (idempotent).
#
# Usage:
#   ./patches/setup-patches.sh [VLLM_PKG_DIR]
# Env:
#   PYTHON_BIN : path to python binary (default: $ENV_DIR/bin/python if ENV_DIR is set, else python3)
#   ENV_DIR    : optional virtualenv root
#   SKIP_TESTS : set to 1 to skip CPU-only unit tests
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -n "${ENV_DIR:-}" ]]; then
  PY="$ENV_DIR/bin/python"
else
  PY="$(command -v python3)"
fi

if [[ -n "${1:-}" ]]; then
  VLLM_ROOT="$1"
else
  VLLM_ROOT="$("$PY" -c "import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)")"
fi

TARGET_DIR="$VLLM_ROOT/models/mistral/mistral_large5/nvidia"
if [[ ! -d "$TARGET_DIR" ]]; then
  echo "ERROR: Mistral5-NemoChonk-Preview vLLM package not found at $VLLM_ROOT" >&2
  exit 1
fi

cp "$HERE/ampere_indexer.py"   "$TARGET_DIR/ampere_indexer.py"
cp "$HERE/ml5_marlin_mxfp8.py" "$TARGET_DIR/ml5_marlin_mxfp8.py"
cp "$HERE/ml5_fitq_moe.py"     "$TARGET_DIR/ml5_fitq_moe.py"

"$PY" "$HERE/apply_patches.py" "$VLLM_ROOT"

if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  echo "=== CPU-only import & unit test check ==="
  CUDA_VISIBLE_DEVICES="" "$PY" "$HERE/test_patches_cpu.py"
fi
