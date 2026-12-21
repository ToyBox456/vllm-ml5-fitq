#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a lightweight non-destructive safetensors delta overlay for Mistral Large 5
(`NemoChonk-Flash-422B` / `NemoChonk-Nano-95B`) by fetching ONLY the edited BF16
tensors via HTTP Range requests from a Hugging Face derivative repo.

The base model directory is never modified:
  - Untouched consolidated shards are symlinked into `--out-dir`.
  - Only the edited BF16 tensors (listed in `bake-stats.txt`) are fetched byte-for-byte
    from Hugging Face and packed into a single delta safetensors file.
  - `consolidated.safetensors.index.json` remaps ONLY those edited keys to the delta
    shard while leaving all remaining keys (incl. bit-identical MXFP4 routed experts)
    pointing at the symlinked base shards.

Compatible with `stream_capture_ml5.py`, `encode_ml5_fitq.py`, and `pack_ml5_fitq_hf.py`
(which look up tensors strictly via `weight_map[key]`). Not intended for raw vLLM
`--load-format mistral` serving directly (pack via `pack_ml5_fitq_hf.py` for clean
vLLM/HF standalone checkpoints).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


USER_AGENT = "vllm-ml5-fitq-overlay/1.0"


def _http_get(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 120,
    retries: int = 5,
    hf_token: str | None = None,
) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if byte_range is not None:
                expected = byte_range[1] - byte_range[0] + 1
                if len(data) != expected:
                    raise IOError(
                        f"Short Range read for {url} [{byte_range[0]}-{byte_range[1]}]: "
                        f"got {len(data)}, expected {expected}"
                    )
            return data
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 10.0))
    raise RuntimeError(f"Failed fetching {url} (range={byte_range}): {last_err}")


def _read_local_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def _read_remote_header(url: str, *, hf_token: str | None = None) -> tuple[int, dict[str, Any]]:
    hlen_bytes = _http_get(url, byte_range=(0, 7), hf_token=hf_token)
    hlen = struct.unpack("<Q", hlen_bytes)[0]
    hdr_bytes = _http_get(url, byte_range=(8, 8 + hlen - 1), hf_token=hf_token)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return 8 + hlen, hdr


def _parse_bake_stats(text: str) -> dict[str, dict[str, float]]:
    parsed: dict[str, dict[str, float]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        key = parts[0]
        kv: dict[str, float] = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = float(v)
        parsed[key] = kv
    return parsed


def build_overlay(
    base_dir: Path,
    hf_repo: str,
    out_dir: Path,
    *,
    revision: str = "main",
    delta_shard_name: str = "abliterated_bf16_delta.safetensors",
    workers: int = 6,
    verify_bake_stats: bool = True,
    hf_token: str | None = None,
) -> None:
    t0 = time.perf_counter()
    base_dir = base_dir.resolve()
    out_dir = out_dir.resolve()
    assert base_dir.is_dir(), f"Missing base_dir: {base_dir}"
    assert (base_dir / "consolidated.safetensors.index.json").is_file(), "Missing base index"
    assert out_dir != base_dir, "Refusing to write overlay into base_dir"

    raw_base = f"https://huggingface.co/{hf_repo}/raw/{revision}"
    res_base = f"https://huggingface.co/{hf_repo}/resolve/{revision}"

    print(f"[overlay] Base  : {base_dir}", flush=True)
    print(f"[overlay] HF    : {hf_repo}@{revision}", flush=True)
    print(f"[overlay] Output: {out_dir}", flush=True)

    # 1. Fetch remote metadata (bake-stats.txt, index, npz, README)
    bake_stats_bytes = _http_get(f"{raw_base}/bake-stats.txt", hf_token=hf_token)
    bake_stats = _parse_bake_stats(bake_stats_bytes.decode("utf-8"))
    target_keys = sorted(bake_stats.keys())
    assert target_keys, "No tensors parsed from bake-stats.txt"
    print(f"[overlay] Parsed {len(target_keys)} edited tensors from bake-stats.txt", flush=True)

    remote_idx_bytes = _http_get(
        f"{raw_base}/consolidated.safetensors.index.json", hf_token=hf_token
    )
    remote_idx = json.loads(remote_idx_bytes.decode("utf-8"))
    remote_wm: dict[str, str] = remote_idx["weight_map"]

    local_idx_path = base_dir / "consolidated.safetensors.index.json"
    local_idx = json.loads(local_idx_path.read_text(encoding="utf-8"))
    local_wm: dict[str, str] = local_idx["weight_map"]

    assert set(local_wm.keys()) == set(remote_wm.keys()), (
        f"Index key mismatch: local={len(local_wm)} remote={len(remote_wm)}"
    )
    for k in target_keys:
        assert k in local_wm and k in remote_wm, f"Target key missing from index: {k}"

    npz_bytes = _http_get(f"{res_base}/abliteration-edit.npz", hf_token=hf_token)
    npz = np.load(io.BytesIO(npz_bytes), allow_pickle=False)
    Q_vec = npz["Q"].astype(np.float64).reshape(-1)  # (dim,)

    readme_bytes = _http_get(f"{raw_base}/README.md", hf_token=hf_token)

    # 2. Fetch remote shard headers for the touched shards and verify against local headers
    touched_shards = sorted({remote_wm[k] for k in target_keys})
    print(
        f"[overlay] Fetching safetensors headers for {len(touched_shards)} touched shards...",
        flush=True,
    )
    remote_headers: dict[str, tuple[int, dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(touched_shards))) as ex:
        futs = {
            ex.submit(_read_remote_header, f"{res_base}/{sf}", hf_token=hf_token): sf
            for sf in touched_shards
        }
        for fut in concurrent.futures.as_completed(futs):
            sf = futs[fut]
            remote_headers[sf] = fut.result()

    local_headers: dict[str, tuple[int, dict[str, Any]]] = {}
    for sf in sorted({local_wm[k] for k in target_keys}):
        local_headers[sf] = _read_local_header(base_dir / sf)

    # 3. Plan delta safetensors layout (deterministic sorted keys, 8-byte aligned header)
    delta_header: dict[str, Any] = {
        "__metadata__": {
            "source_repo": hf_repo,
            "source_revision": revision,
            "base_model": base_dir.name,
            "format": "ml5_delta_overlay_v1",
        }
    }
    plan: list[dict[str, Any]] = []
    cur_off = 0
    for k in target_keys:
        r_sf = remote_wm[k]
        l_sf = local_wm[k]
        r_base, r_hdr = remote_headers[r_sf]
        _, l_hdr = local_headers[l_sf]
        r_meta = r_hdr[k]
        l_meta = l_hdr[k]
        assert r_meta["dtype"] == l_meta["dtype"] == "BF16", (
            f"Unexpected dtype for {k}: remote={r_meta['dtype']} local={l_meta['dtype']}"
        )
        assert r_meta["shape"] == l_meta["shape"], (
            f"Shape mismatch for {k}: remote={r_meta['shape']} local={l_meta['shape']}"
        )
        r_a, r_b = r_meta["data_offsets"]
        l_a, l_b = l_meta["data_offsets"]
        nbytes = r_b - r_a
        assert nbytes == (l_b - l_a), f"Byte-length mismatch for {k}"

        delta_header[k] = {
            "dtype": r_meta["dtype"],
            "shape": r_meta["shape"],
            "data_offsets": [cur_off, cur_off + nbytes],
        }
        plan.append(
            {
                "key": k,
                "remote_shard": r_sf,
                "remote_url": f"{res_base}/{r_sf}",
                "remote_start": r_base + r_a,
                "remote_end": r_base + r_b - 1,
                "nbytes": nbytes,
                "shape": r_meta["shape"],
                "delta_offset": cur_off,
                "expected_after": bake_stats[k].get("after"),
            }
        )
        cur_off += nbytes

    total_bytes = cur_off
    print(
        f"[overlay] Planned {len(plan)} BF16 tensors = {total_bytes / 1024**3:.3f} GiB "
        f"({total_bytes:,} bytes), workers={workers}",
        flush=True,
    )

    # Serialize safetensors header padded to 8-byte alignment
    hdr_bytes = json.dumps(delta_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    data_start = 8 + len(hdr_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_delta = out_dir / f".{delta_shard_name}.tmp"
    final_delta = out_dir / delta_shard_name

    # Pre-create tmp file with header + exact target size
    with open(tmp_delta, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.truncate(data_start + total_bytes)

    # 4. Download all 64 tensors in parallel via HTTP Range, verify each, pwrite at exact offset
    fd = os.open(tmp_delta, os.O_RDWR)
    done_bytes = 0
    done_count = 0
    max_stat_err = 0.0
    tensor_hashes: dict[str, str] = {}

    def _fetch_and_write(item: dict[str, Any]) -> tuple[str, int, float, str]:
        raw = _http_get(
            item["remote_url"],
            byte_range=(item["remote_start"], item["remote_end"]),
            timeout=180,
            retries=6,
            hf_token=hf_token,
        )
        assert len(raw) == item["nbytes"], f"Size mismatch on {item['key']}"
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(item["shape"])
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite values in downloaded tensor {item['key']}")

        stat_err = 0.0
        if verify_bake_stats and item["expected_after"] is not None:
            # Q_vec is (H,), W is (H, C) -> ||Q^T W||_2
            W64 = t.float().numpy().astype(np.float64)
            after_meas = float(np.linalg.norm(Q_vec @ W64))
            stat_err = abs(after_meas - item["expected_after"])
            if stat_err > 5e-5:
                raise ValueError(
                    f"bake-stats mismatch on {item['key']}: "
                    f"measured={after_meas:.5f} expected={item['expected_after']:.5f}"
                )

        # Write atomically at exact tensor offset
        off = data_start + item["delta_offset"]
        written = 0
        mv = memoryview(raw)
        while written < len(raw):
            n = os.pwrite(fd, mv[written:], off + written)
            if n <= 0:
                raise IOError(f"pwrite failed for {item['key']}")
            written += n

        h = hashlib.sha256(raw).hexdigest()[:16]
        return item["key"], item["nbytes"], stat_err, h

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_and_write, item) for item in plan]
            for fut in concurrent.futures.as_completed(futs):
                key, nb, serr, h = fut.result()
                done_count += 1
                done_bytes += nb
                max_stat_err = max(max_stat_err, serr)
                tensor_hashes[key] = h
                if done_count % 8 == 0 or done_count == len(plan):
                    dt = time.perf_counter() - t0
                    mbps = (done_bytes / 1024**2) / max(dt, 1e-3)
                    print(
                        f"[overlay] {done_count:2d}/{len(plan)} tensors | "
                        f"{done_bytes / 1024**3:.2f}/{total_bytes / 1024**3:.2f} GiB | "
                        f"{mbps:.1f} MiB/s | max_bake_stat_err={max_stat_err:.2e}",
                        flush=True,
                    )
        os.fsync(fd)
    finally:
        os.close(fd)

    os.replace(tmp_delta, final_delta)

    # 5. Re-open with safetensors.safe_open to validate container integrity
    with safe_open(str(final_delta), framework="pt", device="cpu") as f:
        opened_keys = sorted(f.keys())
        assert opened_keys == target_keys, "Re-opened delta shard keys mismatch"
        for item in plan:
            sl = f.get_slice(item["key"])
            assert list(sl.get_shape()) == item["shape"], f"Shape mismatch on reopen: {item['key']}"
    print(
        f"[overlay] Verified {final_delta.name} ({final_delta.stat().st_size / 1024**3:.3f} GiB) "
        f"via safetensors.safe_open ({len(plan)}/{len(target_keys)} keys, max_bake_stat_err={max_stat_err:.2e})",
        flush=True,
    )

    # 6. Symlink untouched base consolidated shards & copy metadata
    base_shards = sorted(set(local_wm.values()))
    for sf in base_shards:
        src_p = base_dir / sf
        dst_p = out_dir / sf
        assert src_p.is_file(), f"Missing base shard: {src_p}"
        if dst_p.is_symlink() or dst_p.exists():
            dst_p.unlink()
        dst_p.symlink_to(src_p)

    for fname in ("params.json", "tekken.json", "LICENSE.md"):
        sp = base_dir / fname
        if sp.is_file():
            shutil.copy2(sp, out_dir / fname)

    # Save provenance files from HF abliterated repo
    (out_dir / "abliteration-edit.npz").write_bytes(npz_bytes)
    (out_dir / "bake-stats.txt").write_bytes(bake_stats_bytes)
    (out_dir / "README.abliterated.md").write_bytes(readme_bytes)

    # 7. Write remapped consolidated.safetensors.index.json
    new_wm = dict(local_wm)
    for k in target_keys:
        new_wm[k] = delta_shard_name

    new_idx = {
        "metadata": {
            **local_idx.get("metadata", {}),
            "overlay_source_repo": hf_repo,
            "overlay_delta_shard": delta_shard_name,
            "overlay_edited_tensors": len(target_keys),
        },
        "weight_map": new_wm,
    }
    (out_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(new_idx, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "base_dir": str(base_dir),
        "hf_repo": hf_repo,
        "revision": revision,
        "delta_shard": delta_shard_name,
        "delta_shard_bytes": final_delta.stat().st_size,
        "edited_tensors": len(target_keys),
        "max_bake_stat_err": max_stat_err,
        "tensor_sha256_prefix": tensor_hashes,
    }
    (out_dir / "overlay_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    dt = time.perf_counter() - t0
    print(
        f"[overlay] DONE in {dt:.1f}s -> {out_dir}\n"
        f"  Symlinked base shards : {len(base_shards)}\n"
        f"  Delta shard           : {delta_shard_name} ({final_delta.stat().st_size / 1024**3:.3f} GiB)\n"
        f"  Edited tensors        : {len(target_keys)} (all verified against bake-stats.txt, max_err={max_stat_err:.2e})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ML5 BF16 delta overlay from HF repo via HTTP Range")
    ap.add_argument("--base-dir", required=True, help="Untouched base consolidated model dir")
    ap.add_argument("--hf-repo", required=True, help="HF derivative repo ID")
    ap.add_argument("--out-dir", required=True, help="Output overlay directory")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--delta-shard-name", default="abliterated_bf16_delta.safetensors")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-verify-bake-stats", action="store_true")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    build_overlay(
        Path(args.base_dir),
        args.hf_repo,
        Path(args.out_dir),
        revision=args.revision,
        delta_shard_name=args.delta_shard_name,
        workers=args.workers,
        verify_bake_stats=not args.no_verify_bake_stats,
        hf_token=hf_token,
    )


if __name__ == "__main__":
    main()
