"""
Reproducible 3-Seed 4-Scroll Zero-Shot Cross-Scroll Benchmark:
  Train: PHercParis4 + PHerc0841 + PHerc0139 (canonical +Z recto-aligned)
  Test A: In-Scroll unseen PHercParis4 segments
  Test B: ZERO-SHOT completely unseen scroll PHerc1667 (official Vesuvius ablation scroll)
Usage:
  python scripts/prepare_paris4_data.py
  python scripts/prepare_4scroll_data.py
  python scripts/benchmark_4scroll.py --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bispectrum_bcc import BispectrumHarmonicBCC3D, InkDepthWrapper
from bispectrum_bcc.baselines import MedNeXt3D, ResNet3D_FPN, count_params
from bispectrum_bcc.metrics import compute_ink_metrics, masked_ink_loss, paired_ttest_2sided, set_seed, zscore_tile


def align_scrolls_canonical_recto(payload: dict):
    tr = {k: (v.clone() if isinstance(v, torch.Tensor) else list(v)) for k, v in payload["train_3scroll"].items()}
    tr["vol"][174:210] = torch.flip(tr["vol"][174:210], dims=(1,))
    te_p4 = payload["test_inscroll_p4"]
    te_16 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in payload["test_crossscroll_1667"].items()}
    te_16["vol"] = torch.flip(te_16["vol"], dims=(1,))
    return tr, te_p4, te_16


class CrossScrollSampler:
    def __init__(self, tr_split: dict):
        self.vol_norm = torch.stack([zscore_tile(tr_split["vol"][i].float()) for i in range(len(tr_split["vol"]))], 0)
        self.ink = tr_split["ink"].float()
        self.sup = tr_split["sup"].float()
        self.by_scroll: dict[str, list[int]] = {}
        for i, sc in enumerate(tr_split["scrolls"]):
            self.by_scroll.setdefault(sc, []).append(i)
        self.scroll_names = sorted(self.by_scroll.keys())
        w = np.array([len(self.by_scroll[s]) ** 0.7 for s in self.scroll_names], dtype=np.float64)
        self.scroll_probs = w / w.sum()

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        xs = torch.empty((batch_size, 1, 32, 128, 128), dtype=torch.float32)
        ys = torch.empty((batch_size, 1, 128, 128), dtype=torch.float32)
        ms = torch.empty((batch_size, 1, 128, 128), dtype=torch.float32)
        for b in range(batch_size):
            sc = self.scroll_names[int(rng.choice(len(self.scroll_names), p=self.scroll_probs))]
            idx = self.by_scroll[sc][int(rng.integers(0, len(self.by_scroll[sc])))]
            v, y, m = self.vol_norm[idx], self.ink[idx], self.sup[idx]
            if rng.random() < 0.5:
                v, y, m = torch.flip(v, (1,)), torch.flip(y, (0,)), torch.flip(m, (0,))
            if rng.random() < 0.5:
                v, y, m = torch.flip(v, (2,)), torch.flip(y, (1,)), torch.flip(m, (1,))
            k = int(rng.integers(0, 4))
            if k > 0:
                v, y, m = torch.rot90(v, k, (1, 2)), torch.rot90(y, k, (0, 1)), torch.rot90(m, k, (0, 1))
            dz = int(rng.integers(-2, 3))
            if dz > 0:
                v = torch.cat([v[:1].expand(dz, -1, -1), v[:-dz]], dim=0)
            elif dz < 0:
                v = torch.cat([v[-dz:], v[-1:].expand(-dz, -1, -1)], dim=0)
            v = v * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-0.10, 0.10))
            xs[b, 0], ys[b, 0], ms[b, 0] = v, y, m
        return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True), ms.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_zscore_tta(model: torch.nn.Module, split: dict, device: torch.device):
    model.eval()
    vols = torch.stack([zscore_tile(split["vol"][i].float()) for i in range(len(split["vol"]))], 0)
    preds = []
    for i in range(0, len(vols), 4):
        xb = vols[i : i + 4].unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p0 = torch.sigmoid(model(xb)).float()
            p1 = torch.flip(torch.sigmoid(model(torch.flip(xb, (3,)))).float(), (2,))
            p2 = torch.flip(torch.sigmoid(model(torch.flip(xb, (4,)))).float(), (3,))
            preds.append(((p0 + p1 + p2) / 3.0)[:, 0].cpu().numpy())
    return compute_ink_metrics(np.concatenate(preds, axis=0), split["ink"].numpy(), split["sup"].numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/vesuvius_cross_scroll_4scrolls.pt"))
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--out", type=Path, default=Path("results/repro_4scroll.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.data, weights_only=False)
    tr, te_p4, te_16 = align_scrolls_canonical_recto(payload)
    sampler = CrossScrollSampler(tr)
    seeds = [int(s) for s in args.seeds.split(",")]

    builders = {
        "ResNet3D_FPN_Ink": lambda: InkDepthWrapper(ResNet3D_FPN(1, 16), 16),
        "MedNeXt3D_Ink": lambda: InkDepthWrapper(MedNeXt3D(1, 16, 32, 64, 128), 16),
        "BispectrumHarmonicBCC3D": lambda: InkDepthWrapper(BispectrumHarmonicBCC3D(1, 16, 24, 48, 80, 120, 3), 16),
    }

    results = {"models": {}}
    epochs, steps = 30, 50
    for name, builder in builders.items():
        in_runs, cr_runs, secs = [], [], []
        for seed in seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed)
            m = builder().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=epochs * steps)
            t0 = time.time()
            for _ in range(epochs):
                m.train()
                for _ in range(steps):
                    xb, yb, mb = sampler.sample_batch(2, rng, device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        loss = masked_ink_loss(m(xb), yb, mb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
            el = time.time() - t0
            mi = evaluate_zscore_tta(m, te_p4, device)
            mc = evaluate_zscore_tta(m, te_16, device)
            in_runs.append(mi)
            cr_runs.append(mc)
            secs.append(el)
            print(f"[{name} s{seed}] P4 F0.5={mi['f05']:.4f} AUC={mi['roc_auc']:.4f} | ZS-1667 F0.5={mc['f05']:.4f} AUC={mc['roc_auc']:.4f} ({el:.1f}s)")
            pcount = count_params(m)
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        agg = {"params": pcount, "sec_mean": round(float(np.mean(secs)), 1)}
        for prefix, rlist in [("in", in_runs), ("cr", cr_runs)]:
            for k in ("f05", "f05_best", "ap", "roc_auc", "dice"):
                vals = [r[k] for r in rlist]
                agg[f"{prefix}_{k}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{prefix}_{k}_std"] = round(float(np.std(vals)), 4)
                agg[f"{prefix}_{k}_seeds"] = [round(v, 4) for v in vals]
        results["models"][name] = agg

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved 4-scroll results to {args.out}")


if __name__ == "__main__":
    main()
