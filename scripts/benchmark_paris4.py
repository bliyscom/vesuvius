"""
Reproducible 3-Seed PHercParis4 Held-Out Segment Benchmark:
  ResUNet3D vs ResNet3D_FPN vs MedNeXt3D vs BispectrumHarmonicBCC3D (Ours)
Usage:
  python scripts/prepare_paris4_data.py
  python scripts/benchmark_paris4.py --seeds 42,43,44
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
from bispectrum_bcc.baselines import MedNeXt3D, ResNet3D_FPN, ResUNet3D, count_params
from bispectrum_bcc.metrics import compute_ink_metrics, masked_ink_loss, paired_ttest_2sided, set_seed


class InkPatchSampler:
    def __init__(self, split: dict):
        self.vol = split["vol"].float()
        self.ink = split["ink"].float()
        self.sup = split["sup"].float()
        nz = self.vol[self.vol > 0]
        self.ct_mean = float(nz.mean().item())
        self.ct_std = float(nz.std().clamp(min=1e-4).item())

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        xs = torch.empty((batch_size, 1, 32, 128, 128), dtype=torch.float32)
        ys = torch.empty((batch_size, 1, 128, 128), dtype=torch.float32)
        ms = torch.empty((batch_size, 1, 128, 128), dtype=torch.float32)
        for b in range(batch_size):
            idx = int(rng.integers(0, len(self.vol)))
            v = (self.vol[idx] - self.ct_mean) / self.ct_std
            y, m = self.ink[idx], self.sup[idx]
            if rng.random() < 0.5:
                v, y, m = torch.flip(v, (1,)), torch.flip(y, (0,)), torch.flip(m, (0,))
            if rng.random() < 0.5:
                v, y, m = torch.flip(v, (2,)), torch.flip(y, (1,)), torch.flip(m, (1,))
            k = int(rng.integers(0, 4))
            if k > 0:
                v, y, m = torch.rot90(v, k, (1, 2)), torch.rot90(y, k, (0, 1)), torch.rot90(m, k, (0, 1))
            v = v * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-0.10, 0.10))
            xs[b, 0], ys[b, 0], ms[b, 0] = v, y, m
        return xs.to(device, non_blocking=True), ys.to(device, non_blocking=True), ms.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_tta(model: torch.nn.Module, split: dict, ct_mean: float, ct_std: float, device: torch.device):
    model.eval()
    vols = (split["vol"].float() - ct_mean) / ct_std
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
    ap.add_argument("--data", type=Path, default=Path("data/vesuvius_ink_3d.pt"))
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--out", type=Path, default=Path("results/repro_paris4.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.data, weights_only=False)
    sampler = InkPatchSampler(payload["train"])
    seeds = [int(s) for s in args.seeds.split(",")]

    builders = {
        "ResUNet3D_Ink": lambda: InkDepthWrapper(ResUNet3D(1, 16, 24, 48, 96, 1), 16),
        "ResNet3D_FPN_Ink": lambda: InkDepthWrapper(ResNet3D_FPN(1, 16), 16),
        "MedNeXt3D_Ink": lambda: InkDepthWrapper(MedNeXt3D(1, 16, 32, 64, 128), 16),
        "BispectrumHarmonicBCC3D": lambda: InkDepthWrapper(BispectrumHarmonicBCC3D(1, 16, 24, 48, 80, 120, 3), 16),
    }

    results = {"models": {}}
    epochs, steps = 25, 35
    for name, builder in builders.items():
        runs, secs = [], []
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
            met = evaluate_tta(m, payload["test"], sampler.ct_mean, sampler.ct_std, device)
            runs.append(met)
            secs.append(el)
            print(f"[{name} s{seed}] F0.5={met['f05']:.4f} AP={met['ap']:.4f} AUC={met['roc_auc']:.4f} Dice={met['dice']:.4f} ({el:.1f}s)")
            pcount = count_params(m)
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        agg = {"params": pcount, "sec_mean": round(float(np.mean(secs)), 1), "seeds": runs}
        for k in ("f05", "f05_best", "ap", "roc_auc", "dice"):
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"] = round(float(np.std(vals)), 4)
            agg[f"{k}_seeds"] = [round(v, 4) for v in vals]
        results["models"][name] = agg

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
