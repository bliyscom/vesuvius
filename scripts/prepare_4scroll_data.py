"""
Build the True Multi-Scroll / Zero-Shot Cross-Scroll Vesuvius 3D Ink Dataset:
  - Train Scrolls (3 scrolls):
      * PHercParis4 (5 segs, 120 tiles — reused from local cache)
      * PHerc0841   (3 segs, ~48 tiles — streamed from AWS S3)
      * PHerc0139   (3 segs, ~48 tiles — streamed from AWS S3)
  - Test Set A (Same-Scroll Unseen Segments):
      * PHercParis4 (3 unseen segs, 60 tiles — reused from local cache)
  - Test Set B (TRUE ZERO-SHOT UNSEEN SCROLL — Official Vesuvius Ablation Scroll!):
      * PHerc1667   (3 segs: w013, w018, w023 — 60 unseen tiles + 1 contiguous 512x512 Greek-letter mosaic!)
  - Prints per-scroll depth profiles to verify surface-normal alignment across all 4 scrolls.
"""
from __future__ import annotations

import concurrent.futures
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import zarr

S3_BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
DEPTH_SLICE = slice(38, 70)  # 32 slices centered on slice 54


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


def list_s3_dirs(prefix: str) -> list[str]:
    url = f"{S3_BASE}/?list-type=2&delimiter=/&prefix={prefix}"
    root = ET.fromstring(get_bytes(url).decode())
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return sorted([p.text for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns)])


def list_s3_keys(prefix: str) -> list[str]:
    url = f"{S3_BASE}/?list-type=2&prefix={prefix}"
    root = ET.fromstring(get_bytes(url).decode())
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [k.find("s3:Key", ns).text for k in root.findall(".//s3:Contents", ns)]


def download_zarr_v3_array(s3_prefix: str, local_dir: Path) -> np.ndarray:
    if local_dir.exists():
        return np.asarray(zarr.open_array(str(local_dir), mode="r")[:])
    keys = list_s3_keys(s3_prefix)
    local_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        rel = k[len(s3_prefix):]
        if not rel:
            continue
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(get_bytes(f"{S3_BASE}/{k}"))
    return np.asarray(zarr.open_array(str(local_dir), mode="r")[:])


def collect_scroll_segment(
    scroll: str,
    seg_id: str,
    sv_name: str,
    ink_vol_name: str,
    cache_dir: Path,
    max_tiles: int = 16,
    also_mosaic: bool = False,
):
    ink_dates = list_s3_dirs(f"{scroll}/segments/{seg_id}/ink-labels/{ink_vol_name}/")
    if not ink_dates:
        print(f"  [{scroll}/{seg_id[:20]}] no ink dates found", flush=True)
        return [], None
    lab_prefix = ink_dates[-1]

    tag = f"{scroll}_{seg_id[:16]}"
    ink = download_zarr_v3_array(lab_prefix + "inklabels.zarr/2/", cache_dir / f"{tag}_ink_l2")
    sup = download_zarr_v3_array(lab_prefix + "supervision.zarr/2/", cache_dir / f"{tag}_sup_l2")
    H, W = ink.shape
    ink_b = ink > 0
    sup_b = sup > 0

    ny, nx = H // 128, W // 128
    cands = []
    # Also track per-tile (sup_frac, ink_frac) grid for finding a contiguous 4x4=512x512 mosaic
    grid_score = np.zeros((ny, nx), dtype=np.float32)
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
                if sup_frac > 0.90 and 0.15 <= ink_frac <= 0.50:
                    grid_score[ty, tx] = 1.0 + ink_frac

    cands.sort(key=lambda x: (x[1], x[2]))
    if len(cands) > max_tiles:
        idxs = np.linspace(0, len(cands) - 1, max_tiles, dtype=int)
        cands = [cands[i] for i in idxs]

    sv_prefix = f"{scroll}/segments/{seg_id}/surface-volumes/{sv_name}/2"

    def fetch_tile(ty: int, tx: int):
        url = f"{S3_BASE}/{sv_prefix}/0/{ty}/{tx}"
        try:
            raw = get_bytes(url)
            if len(raw) != 109 * 128 * 128:
                return None
            vol = np.frombuffer(raw, dtype=np.uint8).reshape(109, 128, 128)[DEPTH_SLICE].copy()
            if (vol > 0).mean() < 0.75:
                return None
            return vol
        except Exception:
            return None

    def fetch_cand(item):
        ink_frac, ty, tx, i_tile, s_tile = item
        vol = fetch_tile(ty, tx)
        if vol is None:
            return None
        return {
            "scroll": scroll,
            "seg": seg_id,
            "ty": ty,
            "tx": tx,
            "vol": vol,
            "ink": i_tile,
            "sup": s_tile,
            "ink_frac": ink_frac,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        tiles = [t for t in ex.map(fetch_cand, cands) if t is not None]

    # Optional contiguous 4x4 (512x512) Greek letter mosaic for visual inspection!
    mosaic = None
    if also_mosaic and ny >= 4 and nx >= 4:
        best_s, best_yx = -1.0, (0, 0)
        for y0 in range(ny - 3):
            for x0 in range(nx - 3):
                sc = float(grid_score[y0 : y0 + 4, x0 : x0 + 4].sum())
                if sc > best_s:
                    best_s, best_yx = sc, (y0, x0)
        y0, x0 = best_yx
        if best_s > 10.0:
            coords = [(y0 + dy, x0 + dx) for dy in range(4) for dx in range(4)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                m_vols = list(ex.map(lambda yx: fetch_tile(yx[0], yx[1]), coords))
            if all(v is not None for v in m_vols):
                full_v = np.zeros((32, 512, 512), dtype=np.uint8)
                for k_idx, (dy, dx) in enumerate([(dy, dx) for dy in range(4) for dx in range(4)]):
                    full_v[:, dy * 128 : (dy + 1) * 128, dx * 128 : (dx + 1) * 128] = m_vols[k_idx]
                full_i = ink_b[y0 * 128 : (y0 + 4) * 128, x0 * 128 : (x0 + 4) * 128].copy()
                full_s = sup_b[y0 * 128 : (y0 + 4) * 128, x0 * 128 : (x0 + 4) * 128].copy()
                mosaic = {
                    "scroll": scroll,
                    "seg": seg_id,
                    "tile_origin": (y0, x0),
                    "vol": torch.from_numpy(full_v),
                    "ink": torch.from_numpy(full_i),
                    "sup": torch.from_numpy(full_s),
                }
                print(f"    -> Captured 512x512 Greek-letter mosaic at ({y0},{x0}), ink={full_i[full_s].mean()*100:.1f}%", flush=True)

    ink_mean = float(np.mean([t["ink_frac"] for t in tiles])) if tiles else 0.0
    print(f"  [{scroll}/{seg_id[:20]}] shape=({H},{W}) | {len(tiles)} tiles | mean ink={ink_mean*100:.1f}%", flush=True)
    return tiles, mosaic


def print_depth_profile(name: str, vol: torch.Tensor, ink: torch.Tensor, sup: torch.Tensor):
    v = vol.float()
    deltas = []
    for z in (0, 8, 16, 20, 24, 28):
        vz = v[:, z]
        d = float(vz[ink & sup].mean().item() - vz[(~ink) & sup].mean().item())
        deltas.append(f"z{z:02d}:{d:+.1f}")
    print(f"  Depth profile [{name:14s}]: meanCT={v.mean():.1f}±{v.std():.1f} | " + " ".join(deltas), flush=True)


def main() -> None:
    data_dir = Path("data")
    zarr_cache = data_dir / "zarr_labels"
    t0 = time.time()

    # 1. Reuse existing PHercParis4 tiles
    p4 = torch.load(data_dir / "vesuvius_ink_3d.pt", weights_only=False)
    print(f"Reused PHercParis4: {p4['train']['vol'].shape[0]} Train + {p4['test']['vol'].shape[0]} Test tiles.", flush=True)

    # 2. Fetch PHerc0841 & PHerc0139 (additional training scrolls)
    extra_train_specs = [
        ("PHerc0841", "20260220213127-w00", "2.403um-0.22m-77keV-volume-20260319124803.zarr", "2.403um-volume-20260319124803", 18),
        ("PHerc0841", "20260220214732-auto_grown_20260220144552896", "2.403um-0.22m-77keV-volume-20260319124803.zarr", "2.403um-volume-20260319124803", 18),
        ("PHerc0841", "20260221022814-auto_grown_20260220174252405", "2.403um-0.22m-77keV-volume-20260319124803.zarr", "2.403um-volume-20260319124803", 18),
        ("PHerc0139", "20250831000000-w040_2025083102", "2.399um-0.22m-78keV-volume-20260102150214.zarr", "2.399um-volume-20260102150214", 18),
        ("PHerc0139", "20260115000000-w044_2026011522", "2.399um-0.22m-78keV-volume-20260102150214.zarr", "2.399um-volume-20260102150214", 18),
        ("PHerc0139", "20260317000000-w035_2026031718", "2.399um-0.22m-78keV-volume-20260102150214.zarr", "2.399um-volume-20260102150214", 18),
    ]
    print("\nDownloading additional training scrolls (PHerc0841 + PHerc0139)...", flush=True)
    extra_tiles = []
    for sc, seg, sv, il, mt in extra_train_specs:
        ts, _ = collect_scroll_segment(sc, seg, sv, il, zarr_cache, max_tiles=mt, also_mosaic=False)
        extra_tiles.extend(ts)

    # 3. Fetch PHerc1667 (STRICTLY HELD-OUT ZERO-SHOT TEST SCROLL + 512x512 Greek-letter mosaic!)
    test_scroll_specs = [
        ("PHerc1667", "20240304141531-w013_20240304141531_flatboi", "2.399um-0.22m-78keV-volume-20251217075048.zarr", "2.399um-volume-20251217075048", 20, False),
        ("PHerc1667", "20240304144031-w018_20240304144031_flatboi", "2.399um-0.22m-78keV-volume-20251217075048.zarr", "2.399um-volume-20251217075048", 20, True),
        ("PHerc1667", "20240304161941-w023_20240304161941_flatboi", "2.399um-0.22m-78keV-volume-20251217075048.zarr", "2.399um-volume-20251217075048", 20, False),
    ]
    print("\nDownloading ZERO-SHOT UNSEEN TEST SCROLL (PHerc1667)...", flush=True)
    p1667_tiles = []
    p1667_mosaic = None
    for sc, seg, sv, il, mt, want_m in test_scroll_specs:
        ts, mos = collect_scroll_segment(sc, seg, sv, il, zarr_cache, max_tiles=mt, also_mosaic=want_m)
        p1667_tiles.extend(ts)
        if mos is not None:
            p1667_mosaic = mos

    def pack(tiles: list[dict]) -> dict:
        return {
            "vol": torch.from_numpy(np.stack([t["vol"] for t in tiles], axis=0)),
            "ink": torch.from_numpy(np.stack([t["ink"] for t in tiles], axis=0)),
            "sup": torch.from_numpy(np.stack([t["sup"] for t in tiles], axis=0)),
            "meta": [(t["scroll"], t["seg"], t["ty"], t["tx"]) for t in tiles],
        }

    ex_pack = pack(extra_tiles)
    p1667_pack = pack(p1667_tiles)

    # Combine 3-scroll training set: PHercParis4 + PHerc0841 + PHerc0139
    train_3scroll = {
        "vol": torch.cat([p4["train"]["vol"], ex_pack["vol"]], dim=0),
        "ink": torch.cat([p4["train"]["ink"], ex_pack["ink"]], dim=0),
        "sup": torch.cat([p4["train"]["sup"], ex_pack["sup"]], dim=0),
        "scrolls": ["PHercParis4"] * len(p4["train"]["vol"]) + [m[0] for m in ex_pack["meta"]],
    }

    print("\n=== Per-Scroll Physical Depth-Normal Profiles (Verify Alignment Across All 4 Scrolls!) ===")
    print_depth_profile("PHercParis4", p4["train"]["vol"], p4["train"]["ink"], p4["train"]["sup"])
    m841 = [i for i, m in enumerate(ex_pack["meta"]) if m[0] == "PHerc0841"]
    m139 = [i for i, m in enumerate(ex_pack["meta"]) if m[0] == "PHerc0139"]
    if m841:
        print_depth_profile("PHerc0841", ex_pack["vol"][m841], ex_pack["ink"][m841], ex_pack["sup"][m841])
    if m139:
        print_depth_profile("PHerc0139", ex_pack["vol"][m139], ex_pack["ink"][m139], ex_pack["sup"][m139])
    print_depth_profile("PHerc1667(UN)", p1667_pack["vol"], p1667_pack["ink"], p1667_pack["sup"])

    out_path = data_dir / "vesuvius_cross_scroll_4scrolls.pt"
    torch.save(
        {
            "train_3scroll": train_3scroll,
            "test_inscroll_p4": p4["test"],
            "test_crossscroll_1667": p1667_pack,
            "mosaic_1667": p1667_mosaic,
        },
        out_path,
    )
    print(
        f"\nSaved 4-scroll benchmark dataset to {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!\n"
        f"  Train (3 scrolls: Paris4+0841+0139): {len(train_3scroll['vol'])} tiles\n"
        f"  Test A (In-Scroll unseen Paris4)   : {len(p4['test']['vol'])} tiles\n"
        f"  Test B (ZERO-SHOT unseen PHerc1667): {len(p1667_pack['vol'])} tiles",
        flush=True,
    )


if __name__ == "__main__":
    main()
