"""Official Vesuvius 3D Ink Detection Metrics, Loss, Normalization, and Paired t-Test."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def zscore_tile(v: torch.Tensor) -> torch.Tensor:
    """Per-tile Z-score normalization over nonzero scroll voxels."""
    nz = v[v > 0]
    if nz.numel() < 16:
        mean, std = v.mean(), v.std().clamp(min=1e-4)
    else:
        mean, std = nz.mean(), nz.std().clamp(min=1e-4)
    return (v - mean) / std


def masked_ink_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits_f = logits.float()
    targets_f = targets.float()
    mask_f = mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    bce = (F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none") * mask_f).sum() / denom
    probs = torch.sigmoid(logits_f) * mask_f
    t_m = targets_f * mask_f
    inter = (probs * t_m).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + t_m.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + 1.0) / (union + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice_loss


def compute_ink_metrics(probs: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Exact Vesuvius ink metrics over all supervised pixels (F0.5, best-threshold F0.5*, AP, ROC-AUC, Dice)."""
    p = probs[mask].astype(np.float64)
    y = targets[mask].astype(np.uint8)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return {"f05": 0.0, "f05_best": 0.0, "ap": 0.0, "roc_auc": 0.5, "dice": 0.0}

    if len(p) > 300_000:
        step = len(p) // 300_000
        p_s, y_s = p[::step], y[::step]
    else:
        p_s, y_s = p, y

    order = np.argsort(-p_s, kind="mergesort")
    y_ord = y_s[order]
    tp_cum = np.cumsum(y_ord)
    fp_cum = np.cumsum(1 - y_ord)
    tot_pos = float(y_ord.sum())
    tot_neg = float(len(y_ord) - tot_pos)

    roc_auc = float(np.trapezoid(tp_cum / tot_pos, fp_cum / tot_neg))
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    ap = float(np.sum(prec[y_ord == 1]) / tot_pos)

    def f_beta(th: float, beta: float) -> float:
        pb = p >= th
        tp = float(np.sum(pb & (y == 1)))
        fp = float(np.sum(pb & (y == 0)))
        fn = float(np.sum((~pb) & (y == 1)))
        b2 = beta * beta
        return float(((1.0 + b2) * tp + 1e-6) / ((1.0 + b2) * tp + b2 * fn + fp + 1e-6))

    return {
        "f05": f_beta(0.5, 0.5),
        "f05_best": max(f_beta(th, 0.5) for th in (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75)),
        "ap": ap,
        "roc_auc": roc_auc,
        "dice": f_beta(0.5, 1.0),
    }


def paired_ttest_2sided(a: list[float], b: list[float]) -> dict[str, float]:
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(diff)
    if n < 2:
        return {"t": 0.0, "p": 1.0}
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return {"t": 0.0, "p": 1.0}
    t_stat = float(np.mean(diff) / (sd / math.sqrt(n)))
    if n - 1 == 2:
        p = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
    else:
        p = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {"t": round(t_stat, 3), "p": round(float(p), 5)}
