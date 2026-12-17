"""
One-Command Independent Verification Script for ScrollPrize/villa PR #2990
==========================================================================
Loads all 3 `ScrollPrize/villa`-native checkpoints (`villa_bispectrum_bcc`, `villa_mednext_v1_S`,
`villa_hybrid_3d2d`) directly into `NetworkFromConfig` / `Local3DStem2DUNet` with `strict=True`
(`missing_keys=0, unexpected_keys=0`) and evaluates them head-to-head on the exact same held-out
labeled tiles (60 PHercParis4 held-out tiles + 40 strictly held-out unseen-scroll PHerc1667 tiles
+ 512x512 PHerc1667 Greek-letter mosaic).

Usage (CPU or GPU):
  python verify_villa_pr2990.py \
      --villa-src /path/to/villa/vesuvius/src \
      --data vesuvius_cross_scroll_4scrolls.pt \
      --ckpt-dir villa_pr2990_evidence/checkpoints
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def build_from_json(cfg: dict, model_name: str):
    from vesuvius.ink_detection.models.hybrid_3d2d import Local3DStem2DUNet
    from vesuvius.models.build.build_network_from_config import NetworkFromConfig

    if cfg["builder"] == "network_from_config_3d":
        mgr = SimpleNamespace(
            model_config=dict(cfg["model_config"]),
            train_patch_size=tuple(cfg["patch_size"]),
            train_batch_size=1,
            in_channels=int(cfg["in_channels"]),
            model_name=model_name,
            autoconfigure=bool(cfg["autoconfigure"]),
            spacing=tuple(cfg["spacing"]),
            targets={k: dict(v) for k, v in cfg["targets"].items()},
            enable_deep_supervision=False,
            op_dims=3,
        )
        return NetworkFromConfig(mgr)
    stem_c = int(cfg["stem_channels"])
    mgr_2d = SimpleNamespace(
        model_config=dict(cfg["model_config"]),
        train_patch_size=tuple(cfg["patch_size"][1:]),
        train_batch_size=1,
        in_channels=2 * stem_c,
        model_name=model_name,
        autoconfigure=bool(cfg["autoconfigure"]),
        spacing=tuple(cfg["spacing"]),
        targets={k: dict(v) for k, v in cfg["targets"].items()},
        enable_deep_supervision=False,
        op_dims=2,
    )
    return Local3DStem2DUNet(NetworkFromConfig(mgr_2d), input_depth=int(cfg["patch_size"][0]), stem_channels=stem_c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--villa-src", type=Path, default=Path("vesuvius_proto/villa_fork/vesuvius/src"))
    ap.add_argument("--data", type=Path, default=Path("vesuvius_proto/data/vesuvius_cross_scroll_4scrolls.pt"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("vesuvius_proto/villa_pr2990_evidence/checkpoints"))
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--save-fig", type=Path, default=None, help="Optional path to save side-by-side predictions PNG")
    args = ap.parse_args()

    sys.path.insert(0, str(args.villa_src.resolve()))
    from villa_native_benchmark import compute_ink_metrics, predict_mosaic_512, predict_tiles_tta

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device != "cuda" else "cuda"))
    payload = torch.load(args.data, weights_only=False)
    te_p4 = payload["test_inscroll_p4"]
    te_1667 = payload["test_crossscroll_1667"]
    mos_1667 = payload["mosaic_1667"]

    print(f"=== Independent ScrollPrize/villa PR #2990 Checkpoint Verification on {device} ===", flush=True)
    vis_cache: dict[str, dict] = {}
    for mname in ("villa_hybrid_3d2d", "villa_mednext_v1_S", "villa_bispectrum_bcc"):
        ck_path = args.ckpt_dir / f"{mname}_s42.pt"
        if not ck_path.exists():
            print(f"[SKIP] Missing {ck_path}")
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = build_from_json(ck["villa_config"], mname)
        res = model.load_state_dict(ck["state_dict"], strict=True)
        assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0
        model = model.to(device).eval()

        p4_p = predict_tiles_tta(model, te_p4["vol"], device, batch_size=4)
        zs_p = predict_tiles_tta(model, te_1667["vol"], device, batch_size=4)
        ms_p = predict_mosaic_512(model, mos_1667["vol"], device)

        mp4 = compute_ink_metrics(p4_p, te_p4["ink"].numpy(), te_p4["sup"].numpy())
        mzs = compute_ink_metrics(zs_p, te_1667["ink"].numpy(), te_1667["sup"].numpy())
        mms = compute_ink_metrics(ms_p, mos_1667["ink"].numpy(), mos_1667["sup"].numpy())
        vis_cache[mname] = {"p4": p4_p, "zs": zs_p, "mos": ms_p, "mp4": mp4, "mzs": mzs, "mmos": mms}
        n_p = sum(p.numel() for p in model.parameters())
        print(
            f"[PASS strict=True (0 missing / 0 unexpected)] {mname:22s} | params={n_p:10,d}\n"
            f"  PHercParis4 (60 held-out tiles) : F0.5={mp4['f05']:.4f} | AP={mp4['ap']:.4f} | AUC={mp4['roc_auc']:.4f} | Dice={mp4['dice']:.4f}\n"
            f"  PHerc1667   (40 unseen-scroll)  : F0.5={mzs['f05']:.4f} (best={mzs['f05_best']:.4f}) | AP={mzs['ap']:.4f} | AUC={mzs['roc_auc']:.4f}\n"
            f"  PHerc1667   (512x512 mosaic)    : F0.5={mms['f05']:.4f} | AP={mms['ap']:.4f} | AUC={mms['roc_auc']:.4f}",
            flush=True,
        )

    if args.save_fig and len(vis_cache) >= 2:
        order_m = [k for k in ("villa_hybrid_3d2d", "villa_mednext_v1_S", "villa_bispectrum_bcc") if k in vis_cache]
        ncols = 2 + len(order_m)
        # Select representative held-out tiles (model-agnostic: 50th & 75th percentile of mean AUC across all 3 models)
        def pick_rep_tiles(vols_split, split_key: str) -> list[int]:
            scored = []
            for i in range(len(vols_split["vol"])):
                if float(vols_split["sup"][i].float().mean()) < 0.7:
                    continue
                ifrac = float(vols_split["ink"][i][vols_split["sup"][i] > 0.5].float().mean())
                if not (0.15 <= ifrac <= 0.65):
                    continue
                aucs = [compute_ink_metrics(vis_cache[m][split_key][i], vols_split["ink"][i].numpy(), vols_split["sup"][i].numpy())["roc_auc"] for m in order_m]
                scored.append((float(np.mean(aucs)), i))
            scored.sort()
            if len(scored) < 2:
                return [s[1] for s in scored]
            return [scored[len(scored) // 2][1], scored[(3 * len(scored)) // 4][1]]

        zs_top = pick_rep_tiles(te_1667, "zs")
        p4_top = pick_rep_tiles(te_p4, "p4")

        rows = [
            ("PHerc1667 (Held-Out Scroll)\n512x512 Mosaic", mos_1667["vol"][16].numpy(), mos_1667["ink"].numpy(), mos_1667["sup"].numpy(), {m: vis_cache[m]["mos"] for m in order_m}, {m: vis_cache[m]["mmos"] for m in order_m}),
        ]
        for idx in zs_top:
            rows.append((
                f"PHerc1667 (Held-Out Scroll)\nTile #{idx}",
                te_1667["vol"][idx, 16].numpy(), te_1667["ink"][idx].numpy(), te_1667["sup"][idx].numpy(),
                {m: vis_cache[m]["zs"][idx] for m in order_m},
                {m: compute_ink_metrics(vis_cache[m]["zs"][idx], te_1667["ink"][idx].numpy(), te_1667["sup"][idx].numpy()) for m in order_m},
            ))
        for idx in p4_top:
            rows.append((
                f"PHercParis4 (Held-Out Seg)\nTile #{idx}",
                te_p4["vol"][idx, 16].numpy(), te_p4["ink"][idx].numpy(), te_p4["sup"][idx].numpy(),
                {m: vis_cache[m]["p4"][idx] for m in order_m},
                {m: compute_ink_metrics(vis_cache[m]["p4"][idx], te_p4["ink"][idx].numpy(), te_p4["sup"][idx].numpy()) for m in order_m},
            ))

        fig, axes = plt.subplots(len(rows), ncols, figsize=(3.3 * ncols, 3.1 * len(rows)), dpi=150)
        for r_i, (title, ct, gt, sup_m, pdict, mdict) in enumerate(rows):
            axes[r_i, 0].imshow(ct, cmap="gray"); axes[r_i, 0].set_title(f"{title}\nCT Slice (z=16)", fontsize=9)
            gt_vis = np.zeros((*gt.shape, 3), dtype=np.float32)
            gt_vis[sup_m > 0.5] = [0.15, 0.15, 0.15]
            gt_vis[(sup_m > 0.5) & (gt > 0.5)] = [1.0, 0.9, 0.2]
            axes[r_i, 1].imshow(gt_vis); axes[r_i, 1].set_title("Human GT Ink", fontsize=9)
            for c_i, mn in enumerate(order_m):
                axes[r_i, 2 + c_i].imshow(pdict[mn], cmap="inferno", vmin=0.05, vmax=0.95)
                mt = mdict[mn]
                axes[r_i, 2 + c_i].set_title(f"{mn}\nF0.5={mt['f05']:.3f} | AUC={mt['roc_auc']:.3f}", fontsize=9)
        for ax in axes.flat:
            ax.axis("off")
        plt.tight_layout()
        args.save_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.save_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved side-by-side villa comparison figure to {args.save_fig}!", flush=True)


if __name__ == "__main__":
    main()
