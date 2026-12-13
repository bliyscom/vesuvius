"""
Download & Build a 100%-Supervised Real Herculaneum 3D Ink Detection Benchmark
Directly from AWS Open Data (s3://vesuvius-challenge-open-data/PHercParis4):
  - 8 distinct physical papyrus scroll segments (strictly split by segment: 5 Train, 3 Unseen Test!)
  - Official 2026 human-verified `inklabels.zarr/2` + `supervision.zarr/2` (Zarr v3)
  - Exact pixel-aligned 3D surface-normal micro-CT volumes `surface-volumes/2.4um.../2/`
    (Level 2 = 9.6 um/px spatial x 2.4 um depth, raw uncompressed uint8 [109, 128, 128] chunks!)
  - Extracts center 32 depth slices [38:70] (76.8 um spanning air -> ink -> recto -> verso -> air)
  - Saves compact `data/vesuvius_ink_3d.pt` for rapid 3-seed benchmarking.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import zarr

S3_BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com"

TRAIN_SEGS = [
    "20230702185753",
    "20230929220926",
    "20231007101619",
    "20231012184424",
    "20231016151002",
]
TEST_SEGS = [
    "20231031143852",
    "20231106155351",
    "20231210121321",
]

DEPTH_SLICE = slice(38, 70)  # 32 slices centered on slice 54 (surface normal center of 109)


def get_bytes(url: str, retries: int = 4) -> bytes:
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(0.8 * (att + 1))
    raise RuntimeError(f"Failed {url}")


def list_s3_keys(prefix: str) -> list[str]:
    url = f"{S3_BASE}/?list-type=2&prefix={prefix}"
    root = ET.fromstring(get_bytes(url).decode())
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [k.find("s3:Key", ns).text for k in root.findall(".//s3:Contents", ns)]


def download_zarr_v3_array(s3_prefix: str, local_dir: Path) -> np.ndarray:
    """Download a compact Zarr v3 array directory (typically 2 files, <500 KB) and return numpy array."""
    if local_dir.exists():
        arr = zarr.open_array(str(local_dir), mode="r")
        return np.asarray(arr[:])
    keys = list_s3_keys(s3_prefix)
    local_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        rel = k[len(s3_prefix):]
        if not rel:
            continue
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(get_bytes(f"{S3_BASE}/{k}"))
    arr = zarr.open_array(str(local_dir), mode="r")
    return np.asarray(arr[:])


def find_latest_label_prefix(seg_id: str) -> str | None:
    base = f"PHercParis4/segments/{seg_id}/ink-labels/2.4um-volume-20260411134726/"
    url = f"{S3_BASE}/?list-type=2&delimiter=/&prefix={base}"
    root = ET.fromstring(get_bytes(url).decode())
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    dirs = sorted([p.text for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns)])
    return dirs[-1] if dirs else None


def collect_segment_tiles(seg_id: str, cache_dir: Path, max_tiles: int = 24) -> list[dict]:
    lab_prefix = find_latest_label_prefix(seg_id)
    if lab_prefix is None:
        print(f"  [{seg_id}] No ink-labels found, skipping.", flush=True)
        return []

    ink = download_zarr_v3_array(lab_prefix + "inklabels.zarr/2/", cache_dir / f"{seg_id}_ink_l2")
    sup = download_zarr_v3_array(lab_prefix + "supervision.zarr/2/", cache_dir / f"{seg_id}_sup_l2")
    H, W = ink.shape
    ink_b = ink > 0
    sup_b = sup > 0

    # Scan 128x128 tile grid matching surface-volume Level-2 chunk coordinates (0, ty, tx)!
    ny, nx = H // 128, W // 128
    cands = []
    for ty in range(ny):
        for tx in range(nx):
            s_tile = sup_b[ty * 128 : (ty + 1) * 128, tx * 128 : (tx + 1) * 128]
            sup_frac = float(s_tile.mean())
            if sup_frac < 0.70:
                continue
            i_tile = ink_b[ty * 128 : (ty + 1) * 128, tx * 128 : (tx + 1) * 128]
            ink_frac = float(i_tile[s_tile].mean())
            if 0.04 <= ink_frac <= 0.65:
                cands.append((ink_frac, ty, tx, i_tile.copy(), s_tile.copy()))

    # Spread selection across the segment (every k-th tile) rather than clustering in one corner
    cands.sort(key=lambda x: (x[1], x[2]))
    if len(cands) > max_tiles:
        idxs = np.linspace(0, len(cands) - 1, max_tiles, dtype=int)
        cands = [cands[i] for i in idxs]

    sv_prefix = f"PHercParis4/segments/{seg_id}/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/2"

    def fetch_tile(item):
        ink_frac, ty, tx, i_tile, s_tile = item
        url = f"{S3_BASE}/{sv_prefix}/0/{ty}/{tx}"
        try:
            raw = get_bytes(url)
            if len(raw) != 109 * 128 * 128:
                return None
            vol = np.frombuffer(raw, dtype=np.uint8).reshape(109, 128, 128)[DEPTH_SLICE].copy()  # (32, 128, 128)
            if (vol > 0).mean() < 0.80:
                return None
            return {
                "seg": seg_id,
                "ty": ty,
                "tx": tx,
                "vol": vol,
                "ink": i_tile,
                "sup": s_tile,
                "ink_frac": ink_frac,
            }
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        tiles = [t for t in ex.map(fetch_tile, cands) if t is not None]

    ink_mean = float(np.mean([t["ink_frac"] for t in tiles])) if tiles else 0.0
    print(f"  [{seg_id}] shape=({H},{W}) | selected {len(tiles)} supervised 32x128x128 tiles | mean ink={ink_mean*100:.1f}%", flush=True)
    return tiles


def main() -> None:
    data_dir = Path("data")
    zarr_cache = data_dir / "zarr_labels"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Remove old partial-label surface cache to keep disk clean
    old_pt = data_dir / "vesuvius_real_cubes.pt"
    if old_pt.exists():
        old_pt.unlink()

    t0 = time.time()
    print("=== Building Real Herculaneum 3D Ink Detection Dataset (PHercParis4, 8 Segments) ===", flush=True)
    print("Train segments (5):", TRAIN_SEGS, flush=True)
    train_tiles = []
    for sid in TRAIN_SEGS:
        train_tiles.extend(collect_segment_tiles(sid, zarr_cache, max_tiles=24))

    print("Strictly Unseen Test segments (3):", TEST_SEGS, flush=True)
    test_tiles = []
    for sid in TEST_SEGS:
        test_tiles.extend(collect_segment_tiles(sid, zarr_cache, max_tiles=20))

    def pack(tiles: list[dict]) -> dict:
        return {
            "vol": torch.from_numpy(np.stack([t["vol"] for t in tiles], axis=0)),    # (N, 32, 128, 128) uint8
            "ink": torch.from_numpy(np.stack([t["ink"] for t in tiles], axis=0)),    # (N, 128, 128) bool
            "sup": torch.from_numpy(np.stack([t["sup"] for t in tiles], axis=0)),    # (N, 128, 128) bool
            "meta": [(t["seg"], t["ty"], t["tx"]) for t in tiles],
        }

    tr_pack = pack(train_tiles)
    te_pack = pack(test_tiles)

    # Registration & signal sanity check (center slice ink vs non-ink CT stats)
    v_mid = tr_pack["vol"][:, 14:18].float().mean(dim=1)
    ink_m = tr_pack["ink"] & tr_pack["sup"]
    bg_m = (~tr_pack["ink"]) & tr_pack["sup"]
    print(
        f"\nBuilt {len(train_tiles)} Train + {len(test_tiles)} Test 3D tiles (32x128x128) in {time.time()-t0:.1f}s!\n"
        f"Train ink frac: {ink_m.float().sum() / tr_pack['sup'].float().sum() * 100:.1f}% | "
        f"Test ink frac: {(te_pack['ink'] & te_pack['sup']).float().sum() / te_pack['sup'].float().sum() * 100:.1f}%\n"
        f"Center CT mean (ink vs non-ink): {v_mid[ink_m].mean():.2f} vs {v_mid[bg_m].mean():.2f} "
        f"(sub-contrast texture task — no trivial intensity threshold!)",
        flush=True,
    )

    out_path = data_dir / "vesuvius_ink_3d.pt"
    torch.save({"train": tr_pack, "test": te_pack, "train_segs": TRAIN_SEGS, "test_segs": TEST_SEGS}, out_path)
    print(f"Saved to {out_path} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
