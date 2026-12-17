"""
ScrollPrize/villa Native Held-Out Scroll Ink Benchmark (PR #2990 Verification)
==============================================================================
Trains and evaluates ALL models strictly through `ScrollPrize/villa`'s native model builders
(`NetworkFromConfig` and `Local3DStem2DUNet` from `vesuvius.ink_detection`) on the exact same
4-scroll split:
  - Train (3 scrolls, 228 tiles, 32x128x128): PHercParis4 + PHerc0841 + PHerc0139
  - Held-Out Unseen Segments (60 tiles)     : PHercParis4 (3 unseen segments)
  - STRICTLY HELD-OUT UNSEEN SCROLL (40 tiles + 512x512 mosaic): PHerc1667 (ZERO train tiles!)

Models compared (all built directly via `ScrollPrize/villa` configs, strict=True checkpoints!):
  1. `villa_bispectrum_bcc` : NetworkFromConfig(architecture_type="bispectrum_bcc", z_projection_mode="learned_mlp")
  2. `villa_mednext_v1_S`   : NetworkFromConfig(architecture_type="mednext_v1", mednext_model_id="S", z_projection_mode="learned_mlp")
  3. `villa_hybrid_3d2d`    : Local3DStem2DUNet(NetworkFromConfig(BasicBlockD/ConvBlock 2D U-Net)) [shipped aligned21_hybrid_3d2d baseline]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VILLA_SRC = Path(__file__).resolve().parent / "villa_fork" / "vesuvius" / "src"
if str(VILLA_SRC) not in sys.path:
    sys.path.insert(0, str(VILLA_SRC))

from vesuvius.ink_detection.models.hybrid_3d2d import Local3DStem2DUNet
from vesuvius.models.build.build_network_from_config import NetworkFromConfig


MODEL_CONFIGS: dict[str, dict] = {
    "villa_bispectrum_bcc": {
        "builder": "network_from_config_3d",
        "patch_size": [32, 128, 128],
        "in_channels": 1,
        "autoconfigure": False,
        "spacing": [1.0, 1.0, 1.0],
        "model_config": {
            "architecture_type": "bispectrum_bcc",
            "bispectrum_bcc_channels": [24, 48, 80, 120],
            "bispectrum_bcc_exp_r": [3, 3, 3, 3, 3, 3, 3],
            "bispectrum_bcc_block_counts": [1, 2, 2, 3, 2, 2, 1],
            "bispectrum_bcc_checkpoint_style": "outside_block",
            "bispectrum_bcc_grn": True,
            "z_projection_mode": "learned_mlp",
            "z_projection_mlp_depth": 32,
            "z_projection_mlp_hidden": 64,
        },
        "targets": {"ink": {"out_channels": 1, "activation": "none"}},
    },
    "villa_mednext_v1_S": {
        "builder": "network_from_config_3d",
        "patch_size": [32, 128, 128],
        "in_channels": 1,
        "autoconfigure": False,
        "spacing": [1.0, 1.0, 1.0],
        "model_config": {
            "architecture_type": "mednext_v1",
            "mednext_model_id": "S",
            "mednext_kernel_size": 3,
            "z_projection_mode": "learned_mlp",
            "z_projection_mlp_depth": 32,
            "z_projection_mlp_hidden": 64,
        },
        "targets": {"ink": {"out_channels": 1, "activation": "none"}},
    },
    "villa_hybrid_3d2d": {
        "builder": "local_3d_stem_2d",
        "patch_size": [32, 128, 128],
        "in_channels": 1,
        "stem_channels": 16,
        "autoconfigure": True,
        "spacing": [1.0, 1.0],
        "model_config": {
            "autoconfigure": True,
            "basic_encoder_block": "BasicBlockD",
            "basic_decoder_block": "ConvBlock",
            "z_projection_mode": "none",
            "spacing": [1.0, 1.0],
        },
        "targets": {"ink": {"out_channels": 1, "activation": "none", "z_projection_mode": "none"}},
    },
}


def build_villa_model(name: str, batch_size: int = 4) -> nn.Module:
    cfg = MODEL_CONFIGS[name]
    if cfg["builder"] == "network_from_config_3d":
        mgr = SimpleNamespace(
            model_config=dict(cfg["model_config"]),
            train_patch_size=tuple(cfg["patch_size"]),
            train_batch_size=batch_size,
            in_channels=int(cfg["in_channels"]),
            model_name=name,
            autoconfigure=bool(cfg["autoconfigure"]),
            spacing=tuple(cfg["spacing"]),
            targets={k: dict(v) for k, v in cfg["targets"].items()},
            enable_deep_supervision=False,
            op_dims=3,
        )
        return NetworkFromConfig(mgr)
    if cfg["builder"] == "local_3d_stem_2d":
        stem_c = int(cfg["stem_channels"])
        mgr_2d = SimpleNamespace(
            model_config=dict(cfg["model_config"]),
            train_patch_size=tuple(cfg["patch_size"][1:]),
            train_batch_size=batch_size,
            in_channels=2 * stem_c,
            model_name=name,
            autoconfigure=bool(cfg["autoconfigure"]),
            spacing=tuple(cfg["spacing"]),
            targets={k: dict(v) for k, v in cfg["targets"].items()},
            enable_deep_supervision=False,
            op_dims=2,
        )
        return Local3DStem2DUNet(
            NetworkFromConfig(mgr_2d),
            input_depth=int(cfg["patch_size"][0]),
            stem_channels=stem_c,
        )
    raise ValueError(f"Unknown builder: {cfg['builder']}")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def zscore_slab(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / v.std().clamp(min=1e-4)


def masked_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, sup: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    sup = sup.float()
    denom = sup.sum().clamp(min=1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * sup).sum() / denom
    p = torch.sigmoid(logits) * sup
    t = target * sup
    inter = (p * t).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (union + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice


def compute_ink_metrics(probs: np.ndarray, ink: np.ndarray, sup: np.ndarray) -> dict[str, float]:
    m = sup > 0.5
    p = probs[m].astype(np.float64)
    y = (ink[m] > 0.5).astype(np.uint8)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return {"f05": 0.0, "f05_best": 0.0, "ap": 0.0, "roc_auc": 0.5, "dice": 0.0}

    order = np.argsort(-p, kind="mergesort")
    yo = y[order]
    tp_c = np.cumsum(yo)
    fp_c = np.cumsum(1 - yo)
    tot_p = float(yo.sum())
    tot_n = float(len(yo) - tot_p)
    roc_auc = float(np.trapezoid(tp_c / tot_p, fp_c / tot_n))
    prec = tp_c / np.maximum(tp_c + fp_c, 1.0)
    ap = float(np.sum(prec[yo == 1]) / tot_p)

    def f_beta(th: float, beta: float) -> float:
        pb = p >= th
        tp = float(np.sum(pb & (y == 1)))
        fp = float(np.sum(pb & (y == 0)))
        fn = float(np.sum((~pb) & (y == 1)))
        b2 = beta * beta
        return float(((1.0 + b2) * tp + 1e-6) / ((1.0 + b2) * tp + b2 * fn + fp + 1e-6))

    f05 = f_beta(0.5, 0.5)
    dice = f_beta(0.5, 1.0)
    f05_best = max(f_beta(th, 0.5) for th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70))
    return {"f05": round(f05, 4), "f05_best": round(f05_best, 4), "ap": round(ap, 4), "roc_auc": round(roc_auc, 4), "dice": round(dice, 4)}


def paired_ttest_2sided(a: list[float], b: list[float]) -> dict[str, float]:
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(diff)
    if n < 2:
        return {"t": 0.0, "p": 1.0}
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return {"t": 0.0, "p": 1.0}
    t_stat = float(np.mean(diff) / (sd / math.sqrt(n)))
    p = (1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)) if (n - 1 == 2) else math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {"t": round(t_stat, 3), "p": round(float(p), 5)}


@torch.no_grad()
def predict_tiles_tta(model: nn.Module, vols: torch.Tensor, device: torch.device, batch_size: int = 8) -> np.ndarray:
    model.eval()
    preds = []
    N = len(vols)
    for i in range(0, N, batch_size):
        xb = torch.stack([zscore_slab(vols[j].float()) for j in range(i, min(N, i + batch_size))], 0)[:, None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p0 = torch.sigmoid(model(xb)["ink"].float())
            p1 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(4,)))["ink"].float()), dims=(3,))
            p2 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(3,)))["ink"].float()), dims=(2,))
            p = (p0 + p1 + p2) / 3.0
        preds.append(p[:, 0].cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def predict_mosaic_512(model: nn.Module, vol_32_512_512: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    vol = zscore_slab(vol_32_512_512.float())
    H, W = vol.shape[1], vol.shape[2]
    w1 = torch.hann_window(128, periodic=False, device=device) * 0.9 + 0.1
    w2 = (w1[:, None] * w1[None, :]).float()
    acc = torch.zeros((H, W), dtype=torch.float32, device=device)
    wsum = torch.zeros((H, W), dtype=torch.float32, device=device)
    starts = list(range(0, H - 128 + 1, 64))
    if starts[-1] != H - 128:
        starts.append(H - 128)
    for y0 in starts:
        for x0 in starts:
            xb = vol[:, y0 : y0 + 128, x0 : x0 + 128][None, None].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p0 = torch.sigmoid(model(xb)["ink"].float())[0, 0]
                p1 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(4,)))["ink"].float())[0, 0], dims=(1,))
                p2 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(3,)))["ink"].float())[0, 0], dims=(0,))
                p = (p0 + p1 + p2) / 3.0
            acc[y0 : y0 + 128, x0 : x0 + 128] += p * w2
            wsum[y0 : y0 + 128, x0 : x0 + 128] += w2
    return (acc / wsum.clamp(min=1e-6)).cpu().numpy()


def micro_benchmark(device: torch.device) -> None:
    print("=== Micro-Benchmarking all 3 ScrollPrize/villa Native Models (B=2, 32x128x128) ===", flush=True)
    for name in MODEL_CONFIGS:
        m = build_villa_model(name, batch_size=2).to(device)
        n_p = sum(p.numel() for p in m.parameters())
        x = torch.randn(2, 1, 32, 128, 128, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)["ink"]; y.pow(2).mean().backward()
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(x)["ink"]; y.pow(2).mean().backward()
        torch.cuda.synchronize()
        print(f"  {name:22s} | params={n_p:10,d} | out={tuple(y.shape)} | {(time.time()-t0)/3*1000:6.1f} ms/step | vram={torch.cuda.max_memory_allocated(device)/1e9:.2f} GB", flush=True)
        del m; torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro-only", action="store_true")
    ap.add_argument("--models", type=str, default="villa_bispectrum_bcc,villa_mednext_v1_S,villa_hybrid_3d2d")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.micro_only:
        micro_benchmark(device)
        return

    out_dir = Path("vesuvius_proto/villa_pr2990_evidence")
    ckpt_dir = out_dir / "checkpoints"
    cfg_dir = out_dir / "configs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    # Write exact JSON configs for every model
    for mname, mcfg in MODEL_CONFIGS.items():
        (cfg_dir / f"{mname}.json").write_text(json.dumps(mcfg, indent=2), encoding="utf-8")

    payload = torch.load("vesuvius_proto/data/vesuvius_cross_scroll_4scrolls.pt", weights_only=False)
    tr = payload["train_3scroll"]
    te_p4 = payload["test_inscroll_p4"]
    te_1667 = payload["test_crossscroll_1667"]
    mos_1667 = payload["mosaic_1667"]

    # Balanced multi-scroll sampling weights
    tr_vols = torch.stack([zscore_slab(tr["vol"][i].float()) for i in range(len(tr["vol"]))], 0)
    tr_ink = tr["ink"].float()
    tr_sup = tr["sup"].float()
    by_scroll: dict[str, list[int]] = {}
    for i, sc in enumerate(tr["scrolls"]):
        by_scroll.setdefault(str(sc), []).append(i)
    scroll_names = sorted(by_scroll.keys())
    sw = np.array([len(by_scroll[s]) ** 0.75 for s in scroll_names], dtype=np.float64)
    scroll_probs = sw / sw.sum()

    res_path = out_dir / "villa_native_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"models": {}}

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    B = args.batch_size

    # Keep seed-42 predictions for side-by-side visual comparison on the exact same labeled tiles!
    vis_cache: dict[str, dict] = {}

    for mname in model_names:
        existing = results["models"].get(mname, {})
        p4_map = dict(existing.get("p4_seeds_map", {}))
        zs_map = dict(existing.get("zs1667_seeds_map", {}))
        mos_map = dict(existing.get("mos1667_seeds_map", {}))
        secs_map = dict(existing.get("secs_map", {}))
        pcount = existing.get("params")

        print(f"\n=== {mname} (ScrollPrize/villa Native) ===", flush=True)
        for seed in seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed)
            m = build_villa_model(mname, batch_size=B).to(device)
            pcount = sum(p.numel() for p in m.parameters())
            lr = 1e-3 if mname != "villa_hybrid_3d2d" else 1e-3
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=args.epochs * args.steps_per_epoch)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()

            for ep in range(1, args.epochs + 1):
                m.train()
                ep_loss = 0.0
                for _ in range(args.steps_per_epoch):
                    xs, ys, ss = [], [], []
                    for _ in range(B):
                        sc = scroll_names[int(rng.choice(len(scroll_names), p=scroll_probs))]
                        idx = by_scroll[sc][int(rng.integers(0, len(by_scroll[sc])))]
                        v, y, s = tr_vols[idx], tr_ink[idx], tr_sup[idx]
                        if rng.random() < 0.5:
                            v, y, s = torch.flip(v, dims=(2,)), torch.flip(y, dims=(1,)), torch.flip(s, dims=(1,))
                        if rng.random() < 0.5:
                            v, y, s = torch.flip(v, dims=(1,)), torch.flip(y, dims=(0,)), torch.flip(s, dims=(0,))
                        k = int(rng.integers(0, 4))
                        if k > 0:
                            v = torch.rot90(v, k=k, dims=(1, 2))
                            y = torch.rot90(y, k=k, dims=(0, 1))
                            s = torch.rot90(s, k=k, dims=(0, 1))
                        v = v * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-0.10, 0.10))
                        xs.append(v); ys.append(y); ss.append(s)
                    xb = torch.stack(xs, 0)[:, None].to(device, non_blocking=True)
                    yb = torch.stack(ys, 0)[:, None].to(device, non_blocking=True)
                    sb = torch.stack(ss, 0)[:, None].to(device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits = m(xb)["ink"]
                        loss = masked_bce_dice_loss(logits, yb, sb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    ep_loss += float(loss.item())
                if ep in (1, args.epochs // 2, args.epochs):
                    print(
                        f"  [s{seed}] ep {ep:2d}/{args.epochs} | loss={ep_loss/args.steps_per_epoch:.4f} | "
                        f"{time.time()-t0:.1f}s | vram={torch.cuda.max_memory_allocated(device)/1e9:.2f}GB",
                        flush=True,
                    )

            el = time.time() - t0
            secs_map[str(seed)] = round(el, 1)

            pred_p4 = predict_tiles_tta(m, te_p4["vol"], device)
            pred_1667 = predict_tiles_tta(m, te_1667["vol"], device)
            pred_mos = predict_mosaic_512(m, mos_1667["vol"], device)

            mp4 = compute_ink_metrics(pred_p4, te_p4["ink"].numpy(), te_p4["sup"].numpy())
            mzs = compute_ink_metrics(pred_1667, te_1667["ink"].numpy(), te_1667["sup"].numpy())
            mmos = compute_ink_metrics(pred_mos, mos_1667["ink"].numpy(), mos_1667["sup"].numpy())

            p4_map[str(seed)] = mp4
            zs_map[str(seed)] = mzs
            mos_map[str(seed)] = mmos
            print(
                f"  >>> [s{seed}] HELD-OUT PHercParis4 (60 tiles): F0.5={mp4['f05']:.4f} AP={mp4['ap']:.4f} AUC={mp4['roc_auc']:.4f} Dice={mp4['dice']:.4f}\n"
                f"  >>> [s{seed}] ZERO-SHOT PHerc1667  (40 tiles): F0.5={mzs['f05']:.4f} (best={mzs['f05_best']:.4f}) AP={mzs['ap']:.4f} AUC={mzs['roc_auc']:.4f}\n"
                f"  >>> [s{seed}] ZERO-SHOT PHerc1667  (512x512) : F0.5={mmos['f05']:.4f} AP={mmos['ap']:.4f} AUC={mmos['roc_auc']:.4f} | {el:.1f}s",
                flush=True,
            )

            # Save strict villa-native checkpoint for seed 42 (all 3 models!) so villa-review[bot] can load & reproduce ALL THREE!
            if seed == 42:
                ck_path = ckpt_dir / f"{mname}_s42.pt"
                torch.save(
                    {
                        "model_name": mname,
                        "villa_config": MODEL_CONFIGS[mname],
                        "seed": seed,
                        "metrics_p4": mp4,
                        "metrics_zs1667": mzs,
                        "metrics_mos1667": mmos,
                        "state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
                    },
                    ck_path,
                )
                vis_cache[mname] = {"mos": pred_mos, "p4": pred_p4, "zs": pred_1667, "mp4": mp4, "mzs": mzs, "mmos": mmos}

            del m; torch.cuda.empty_cache()

        okeys = sorted(p4_map.keys(), key=lambda x: int(x))
        agg = {
            "params": pcount,
            "sec_mean": round(float(np.mean([secs_map[k] for k in okeys])), 1),
            "p4_seeds_map": p4_map,
            "zs1667_seeds_map": zs_map,
            "mos1667_seeds_map": mos_map,
            "secs_map": secs_map,
        }
        for pref, sm in [("p4", p4_map), ("zs1667", zs_map), ("mos1667", mos_map)]:
            for k in ("f05", "f05_best", "ap", "roc_auc", "dice"):
                vals = [sm[s][k] for s in okeys]
                agg[f"{pref}_{k}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{pref}_{k}_std"] = round(float(np.std(vals)), 4)
                agg[f"{pref}_{k}_seeds"] = [round(v, 4) for v in vals]
        results["models"][mname] = agg
        res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Paired t-tests: villa_bispectrum_bcc vs both villa baselines
    if "villa_bispectrum_bcc" in results["models"]:
        ours = results["models"]["villa_bispectrum_bcc"]
        ptests = {}
        for bn in ("villa_mednext_v1_S", "villa_hybrid_3d2d"):
            if bn in results["models"] and len(ours["p4_f05_seeds"]) == len(results["models"][bn]["p4_f05_seeds"]) >= 2:
                base = results["models"][bn]
                ptests[bn] = {
                    pref: {k: paired_ttest_2sided(ours[f"{pref}_{k}_seeds"], base[f"{pref}_{k}_seeds"]) for k in ("f05", "ap", "roc_auc", "dice")}
                    for pref in ("p4", "zs1667", "mos1667")
                }
        if ptests:
            results["paired_tests"] = ptests
            res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Render side-by-side predictions on the exact same labeled held-out tiles (512x512 PHerc1667 + 3 held-out tiles!)
    if len(vis_cache) >= 2:
        order_m = [k for k in ("villa_hybrid_3d2d", "villa_mednext_v1_S", "villa_bispectrum_bcc") if k in vis_cache]
        ncols = 2 + len(order_m)
        # Pick 2 high-ink held-out PHerc1667 tiles + 1 held-out PHercParis4 tile + the 512x512 PHerc1667 mosaic
        zs_ink_fracs = [(i, float(te_1667["ink"][i][te_1667["sup"][i] > 0.5].float().mean())) for i in range(len(te_1667["vol"]))]
        zs_top = [i for i, _ in sorted(zs_ink_fracs, key=lambda t: abs(t[1] - 0.35))[:2]]
        p4_ink_fracs = [(i, float(te_p4["ink"][i][te_p4["sup"][i] > 0.5].float().mean())) for i in range(len(te_p4["vol"]))]
        p4_top = [i for i, _ in sorted(p4_ink_fracs, key=lambda t: abs(t[1] - 0.30))[:1]]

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

        fig, axes = plt.subplots(len(rows), ncols, figsize=(3.4 * ncols, 3.3 * len(rows)), dpi=150)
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
        fig_path = out_dir / "villa_side_by_side_heldout.png"
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved side-by-side villa comparison figure to {fig_path}!", flush=True)

    print("\n================ SCROLLPRIZE/VILLA NATIVE HELD-OUT SCROLL SUMMARY (3 SEEDS) ================", flush=True)
    for kn, v in results["models"].items():
        print(
            f"{kn:22s} | params={v['params']:10,d} | "
            f"P4(60): F0.5={v['p4_f05_mean']:.4f} AP={v['p4_ap_mean']:.4f} AUC={v['p4_roc_auc_mean']:.4f} | "
            f"ZS-1667(40): F0.5={v['zs1667_f05_mean']:.4f} AP={v['zs1667_ap_mean']:.4f} AUC={v['zs1667_roc_auc_mean']:.4f} | "
            f"Mos-1667: F0.5={v['mos1667_f05_mean']:.4f} AUC={v['mos1667_roc_auc_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
