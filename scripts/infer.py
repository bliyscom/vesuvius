"""
One-Command Sliding-Window 3x-TTA Inference CLI for BispectrumHarmonicBCC3D (v8)
================================================================================
Example:
    python scripts/infer.py --checkpoint checkpoints/bispectrum_bcc_v8_4scroll_s43.pt \
        --volume path/to/surface_volume.npy --out ink_prediction.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bispectrum_bcc import BispectrumHarmonicBCC3D, InkDepthWrapper
from bispectrum_bcc.metrics import zscore_tile


@torch.no_grad()
def infer_volume(
    model: torch.nn.Module,
    vol: torch.Tensor,
    norm_cfg: dict,
    device: torch.device,
    tile_hw: int = 128,
    stride: int = 64,
) -> np.ndarray:
    """Sliding-window cosine-blended 3x-TTA ink probability map for a (32, H, W) CT volume."""
    model.eval()
    D, H, W = vol.shape
    assert D == 32, f"Expected 32 depth slices, got {D} (center-crop 32 slices around the papyrus surface)."

    pad_h = (tile_hw - H % stride) % stride if H > tile_hw else max(0, tile_hw - H)
    pad_w = (tile_hw - W % stride) % stride if W > tile_hw else max(0, tile_hw - W)
    if pad_h or pad_w:
        vol = torch.nn.functional.pad(vol.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
    _, Hp, Wp = vol.shape

    w1 = torch.hann_window(tile_hw, periodic=False, device=device) * 0.9 + 0.1
    w2 = (w1[:, None] * w1[None, :]).float()
    acc = torch.zeros((Hp, Wp), dtype=torch.float32, device=device)
    wsum = torch.zeros((Hp, Wp), dtype=torch.float32, device=device)

    mode = norm_cfg.get("mode", "per_tile_zscore")
    ys = list(range(0, max(1, Hp - tile_hw + 1), stride))
    xs = list(range(0, max(1, Wp - tile_hw + 1), stride))
    if ys[-1] != Hp - tile_hw:
        ys.append(Hp - tile_hw)
    if xs[-1] != Wp - tile_hw:
        xs.append(Wp - tile_hw)

    for y0 in ys:
        for x0 in xs:
            patch = vol[:, y0 : y0 + tile_hw, x0 : x0 + tile_hw].float()
            if mode == "global_zscore":
                patch = (patch - norm_cfg["ct_mean"]) / norm_cfg["ct_std"]
            else:
                patch = zscore_tile(patch)
            xb = patch[None, None].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p0 = torch.sigmoid(model(xb)).float()[0, 0]
                p1 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(3,)))).float()[0, 0], dims=(0,))
                p2 = torch.flip(torch.sigmoid(model(torch.flip(xb, dims=(4,)))).float()[0, 0], dims=(1,))
                p = (p0 + p1 + p2) / 3.0
            acc[y0 : y0 + tile_hw, x0 : x0 + tile_hw] += p * w2
            wsum[y0 : y0 + tile_hw, x0 : x0 + tile_hw] += w2

    return (acc / wsum.clamp(min=1e-6))[:H, :W].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="BispectrumHarmonicBCC3D 3D->2D Ink Inference")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    ap.add_argument("--volume", type=Path, required=True, help="Path to (32, H, W) .npy or .pt volume")
    ap.add_argument("--flip-z", action="store_true", help="Flip depth axis if surface normal is -Z oriented")
    ap.add_argument("--out", type=Path, default=Path("ink_prediction.png"), help="Output PNG path")
    ap.add_argument("--save-npy", type=Path, default=None, help="Optional path to save float32 probability map")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = InkDepthWrapper(
        BispectrumHarmonicBCC3D(
            in_ch=cfg["in_ch"], out_ch=cfg["out_ch"],
            c1=cfg["c1"], c2=cfg["c2"], c3=cfg["c3"], c4=cfg["c4"], exp_r=cfg["exp_r"],
        ),
        feat_ch=cfg["feat_ch"],
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)

    arr = np.load(args.volume) if args.volume.suffix == ".npy" else torch.load(args.volume, weights_only=False)
    vol = torch.as_tensor(arr)
    if args.flip_z:
        vol = torch.flip(vol, dims=(0,))

    prob = infer_volume(model, vol, ck.get("norm", {}), device)
    if args.save_npy:
        np.save(args.save_npy, prob)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), dpi=150)
    axes[0].imshow(vol[20:28].float().mean(0).numpy(), cmap="gray")
    axes[0].set_title("Input Micro-CT (Recto Slices)")
    axes[1].imshow(prob, cmap="inferno", vmin=0, vmax=1)
    axes[1].set_title("BispectrumHarmonicBCC3D Ink Prob.")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ink prediction to {args.out} (mean prob={prob.mean():.3f})")


if __name__ == "__main__":
    main()
