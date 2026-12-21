#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Package a standalone HuggingFace-ready Mistral Large 5 (`NemoChonk-Nano` / `NemoChonk-Flash`)
FITQ-t3 model directory.

Actions:
  1. Reads `fitq_t3/manifest.json` to find every MoE layer covered by FITQ (`ck_prefix`).
  2. Streams all non-FITQ tensors (BF16 dense/attn/shared/embed/lm_head/router/indexer/norms/
     Vision/MTP-dense) from the source consolidated safetensors into clean <=5 GiB shards
     (`consolidated-00001-of-0000N.safetensors` + `consolidated.safetensors.index.json`),
     stripping only the superseded MXFP4 routed-expert tensors (`<ck_prefix>.experts.*.w{1,2}.weight*`).
  3. Copies `params.json`, `tekken.json`, `LICENSE.md`, writes `NOTICE` (`Attribution notice: 2026 - Mistral`).
  4. Copies (or moves with `--move-fitq`) `fitq_t3/manifest.json` + all `fitq_t3/layer_*.bin` into
     `<out_dir>/fitq_t3/` and verifies exact file sizes and tensor completeness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_superseded_expert_key(key: str, fitq_ck_prefixes: set[str]) -> bool:
    for pfx in fitq_ck_prefixes:
        if key.startswith(f"{pfx}.experts.") and (
            key.endswith(".w1.weight")
            or key.endswith(".w1.weight_scale")
            or key.endswith(".w2.weight")
            or key.endswith(".w2.weight_scale")
        ):
            return True
    return False


def pack_hf_dir(
    src_model_dir: Path,
    fitq_dir: Path,
    out_dir: Path,
    *,
    max_shard_bytes: int = 5 * 1024**3,
    move_fitq: bool = False,
    base_model_label: str | None = None,
) -> None:
    t0 = time.perf_counter()
    manifest_src = fitq_dir / "manifest.json"
    assert manifest_src.is_file(), f"Missing {manifest_src}"
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    fitq_ck_prefixes = {ent["ck_prefix"] for ent in manifest["layers"].values()}
    print(
        f"[pack] Source={src_model_dir.name} | FITQ layers={len(fitq_ck_prefixes)} "
        f"| Out={out_dir}",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    idx_src = json.loads((src_model_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wm_src: dict[str, str] = idx_src["weight_map"]

    kept_keys: list[str] = []
    skipped_keys = 0
    for k in sorted(wm_src.keys()):
        if _is_superseded_expert_key(k, fitq_ck_prefixes):
            skipped_keys += 1
        else:
            kept_keys.append(k)
    print(f"[pack] Tensor filter: keeping {len(kept_keys):,} tensors, stripping {skipped_keys:,} superseded MXFP4 expert tensors", flush=True)

    # Group kept keys by source shard to read each source shard sequentially once
    by_src_shard: dict[str, list[str]] = {}
    for k in kept_keys:
        by_src_shard.setdefault(wm_src[k], []).append(k)

    # Stream kept tensors into <=max_shard_bytes output shards
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 0
    tmp_shards: list[tuple[Path, list[str]]] = []
    total_st_bytes = 0

    def _flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx, total_st_bytes
        if not shard_tensors:
            return
        shard_idx += 1
        tmp_p = out_dir / f".shard_{shard_idx:05d}.safetensors.tmp"
        save_file(shard_tensors, str(tmp_p))
        sz = tmp_p.stat().st_size
        total_st_bytes += sz
        tmp_shards.append((tmp_p, list(shard_tensors.keys())))
        print(
            f"[pack] Wrote shard {shard_idx}: {len(shard_tensors)} tensors, {sz / 1024**3:.2f} GiB",
            flush=True,
        )
        shard_tensors = {}
        shard_bytes = 0

    for sf in sorted(by_src_shard.keys()):
        with safe_open(str(src_model_dir / sf), framework="pt", device="cpu") as f:
            for k in by_src_shard[sf]:
                t = f.get_tensor(k)
                tb = t.numel() * t.element_size()
                if shard_tensors and (shard_bytes + tb > max_shard_bytes):
                    _flush_shard()
                shard_tensors[k] = t
                shard_bytes += tb
    _flush_shard()

    n_shards = len(tmp_shards)
    new_weight_map: dict[str, str] = {}
    for i, (tmp_p, keys) in enumerate(tmp_shards, start=1):
        final_name = f"consolidated-{i:05d}-of-{n_shards:05d}.safetensors"
        os.replace(tmp_p, out_dir / final_name)
        for k in keys:
            new_weight_map[k] = final_name

    new_index = {
        "metadata": {
            "total_size": total_st_bytes,
            "format": "ml5_fitq_v1",
            "fitq_dir": "fitq_t3",
        },
        "weight_map": new_weight_map,
    }
    (out_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    # Copy metadata & license files
    for fname in ("params.json", "tekken.json", "LICENSE.md", "abliteration-edit.npz", "bake-stats.txt"):
        sp = src_model_dir / fname
        if sp.is_file():
            shutil.copy2(sp, out_dir / fname)
            print(f"[pack] Copied {fname}", flush=True)

    base_label = base_model_label or f"mistralai/{src_model_dir.name}"
    (out_dir / "NOTICE").write_text(
        "Attribution notice: 2026 - Mistral\n"
        f"Quantized derivative of {base_label} using variable-width FITQ 1.0 (t3) "
        "with lossless w2==0 dead-neuron removal.\n",
        encoding="utf-8",
    )

    # Copy or move fitq_t3 payload (manifest.json + layer_*.bin)
    dst_fitq = out_dir / "fitq_t3"
    dst_fitq.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_src, dst_fitq / "manifest.json")

    same_dev = os.stat(fitq_dir).st_dev == os.stat(dst_fitq).st_dev
    total_fitq_bytes = (dst_fitq / "manifest.json").stat().st_size
    bin_files = [ent["file"] for ent in manifest["layers"].values()]
    for bi, bname in enumerate(bin_files, start=1):
        src_b = fitq_dir / bname
        dst_b = dst_fitq / bname
        if dst_b.is_file() and (not src_b.is_file() or dst_b.stat().st_size == src_b.stat().st_size):
            total_fitq_bytes += dst_b.stat().st_size
        else:
            assert src_b.is_file(), f"Missing FITQ bin: {src_b}"
            src_sz = src_b.stat().st_size
            if move_fitq and same_dev:
                os.replace(src_b, dst_b)
                assert dst_b.stat().st_size == src_sz, f"Size mismatch on {bname}"
            else:
                tmp_b = dst_fitq / f"{bname}.tmp"
                shutil.copy2(src_b, tmp_b)
                assert tmp_b.stat().st_size == src_sz, f"Size mismatch on {bname}"
                os.replace(tmp_b, dst_b)
            total_fitq_bytes += src_sz
        if bi % 5 == 0 or bi == len(bin_files):
            print(
                f"[pack] FITQ bins {bi}/{len(bin_files)} ({total_fitq_bytes / 1024**3:.2f} GiB)",
                flush=True,
            )

    if move_fitq and not same_dev:
        # Remove source bins ONLY after every destination bin size is verified
        for bname in bin_files:
            assert (dst_fitq / bname).stat().st_size == (fitq_dir / bname).stat().st_size
        for bname in bin_files:
            (fitq_dir / bname).unlink()
        print(f"[pack] Removed {len(bin_files)} source FITQ .bin files from {fitq_dir} (--move-fitq)", flush=True)
    elif move_fitq and same_dev:
        print(f"[pack] Moved {len(bin_files)} FITQ .bin files atomically on same filesystem (--move-fitq)", flush=True)

    # Copy per-layer quality meta summaries to fitq_t3/encode_stats.json for README/provenance
    layer_stats: dict[str, Any] = {}
    for lk in manifest["layers"]:
        mp = fitq_dir / f"layer_{lk}.meta.json"
        if mp.is_file():
            layer_stats[lk] = json.loads(mp.read_text(encoding="utf-8")).get("stats", {})
    if layer_stats:
        (dst_fitq / "encode_stats.json").write_text(
            json.dumps(layer_stats, indent=2) + "\n", encoding="utf-8"
        )

    dt = time.perf_counter() - t0
    print(
        f"[pack] DONE in {dt:.1f}s -> {out_dir}\n"
        f"  Safetensors ({n_shards} shards): {total_st_bytes / 1024**3:.3f} GiB ({len(kept_keys):,} tensors)\n"
        f"  FITQ t3 ({len(bin_files)} layers)  : {total_fitq_bytes / 1024**3:.3f} GiB\n"
        f"  Total HF repo size       : {(total_st_bytes + total_fitq_bytes) / 1024**3:.3f} GiB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Package standalone HF-ready ML5 FITQ directory")
    ap.add_argument("--src-model-dir", required=True)
    ap.add_argument("--fitq-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-shard-gb", type=float, default=4.8)
    ap.add_argument("--move-fitq", action="store_true", help="Move source .bin files (instant on same FS, or verified copy+unlink across FS)")
    ap.add_argument("--base-model-label", default=None, help="Override lineage label in NOTICE")
    args = ap.parse_args()
    pack_hf_dir(
        Path(args.src_model_dir).resolve(),
        Path(args.fitq_dir).resolve(),
        Path(args.out_dir).resolve(),
        max_shard_bytes=int(args.max_shard_gb * 1024**3),
        move_fitq=args.move_fitq,
        base_model_label=args.base_model_label,
    )


if __name__ == "__main__":
    main()
