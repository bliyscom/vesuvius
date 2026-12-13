"""
Unit & Mathematical Symmetry Verification Suite for BispectrumHarmonicBCC3D:
  1. Verifies exact C_4 (90-deg in-plane SO(2)) equivariance/invariance of all 8 multipole &
     Clebsch-Gordan bispectrum invariants (e_dz, e_xy, q_zz, a_fib, a_tilt, phi_par, phi_cross, psi_crust).
  2. Verifies exact Z -> -Z surface-normal flip invariance of all 8 invariants!
  3. Verifies ScrollPrize/villa NetworkFromConfig Encoder/Decoder contract (output_channels,
     strides, deep_supervision, shared decoder num_classes=None, outside_block checkpointing, backward pass).
  4. Verifies standalone BispectrumHarmonicBCC3D + InkDepthWrapper parameter count and forward/backward pass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bispectrum_bcc import (
    BispectrumBCCDecoder,
    BispectrumBCCEncoder,
    BispectrumHarmonicBCC3D,
    BispectrumMultipoleInvariants3D,
    InkDepthWrapper,
)
from bispectrum_bcc.model import _build_orth19_sh9_basis


def test_clebsch_gordan_symmetry_invariance() -> None:
    """Prove exact in-plane 90-deg SO(2) and Z-flip invariance of the 8 bispectrum invariants."""
    torch.manual_seed(0)
    _, _, sh_bank = _build_orth19_sh9_basis()
    mod = BispectrumMultipoleInvariants3D(16, sh_bank)
    xs = torch.randn(1, 4, 12, 12, 12)

    # 1. In-plane 90-degree rotation (H, W) -> check interior voxels (avoid border padding)
    inv_orig = mod.extract_invariants(xs)
    xs_rot = torch.rot90(xs, k=1, dims=(3, 4))
    inv_rot = mod.extract_invariants(xs_rot)

    names = ("e_dz", "e_xy", "q_zz", "a_fib", "a_tilt", "phi_par", "phi_cross", "psi_crust")
    for name, a, b in zip(names, inv_orig, inv_rot):
        a_rot = torch.rot90(a, k=1, dims=(3, 4))
        err = (a_rot[:, :, 2:-2, 2:-2, 2:-2] - b[:, :, 2:-2, 2:-2, 2:-2]).abs().max().item()
        assert err < 1e-5, f"SO(2) rotation symmetry broken for {name}: max_err={err}"

    # 2. Surface-normal inversion Z -> -Z: ALL 8 invariants must be strictly even (+1)!
    xs_zflip = torch.flip(xs, dims=(2,))
    inv_zflip = mod.extract_invariants(xs_zflip)
    for name, a, b in zip(names, inv_orig, inv_zflip):
        a_zf = torch.flip(a, dims=(2,))
        err = (a_zf[:, :, 2:-2, 2:-2, 2:-2] - b[:, :, 2:-2, 2:-2, 2:-2]).abs().max().item()
        assert err < 1e-5, f"Z-flip parity symmetry broken for {name}: max_err={err}"

    print("[PASS] All 8 SO(2) x Z_2 multipole & Clebsch-Gordan bispectrum invariants verified (< 1e-5)!")


def test_villa_encoder_decoder_contract() -> None:
    """Verify exact drop-in compatibility with ScrollPrize/villa NetworkFromConfig."""
    enc = BispectrumBCCEncoder(input_channels=1, checkpoint_style="outside_block")
    dec_ds = BispectrumBCCDecoder(encoder=enc, num_classes=2, deep_supervision=True)
    dec_shared = BispectrumBCCDecoder(encoder=enc, num_classes=None, deep_supervision=False)

    assert enc.ndim == 3
    assert enc.output_channels == [24, 48, 80, 120]
    assert enc.strides == [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8)]
    assert dec_ds.encoder is enc

    x = torch.randn(1, 1, 16, 32, 32, requires_grad=True)
    feats = enc(x)
    assert [f.shape[1] for f in feats] == enc.output_channels

    outs = dec_ds(feats)
    assert isinstance(outs, list) and len(outs) == 4
    assert outs[0].shape == (1, 2, 16, 32, 32)
    sum(o.pow(2).mean() for o in outs).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    feat_out = dec_shared(enc(torch.randn(1, 1, 16, 32, 32)))
    assert feat_out.shape == (1, 24, 16, 32, 32)

    n_params = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec_ds.parameters())
    print(f"[PASS] ScrollPrize/villa Encoder/Decoder contract verified! params={n_params:,}")


def test_standalone_ink_model_and_checkpoint() -> None:
    """Verify standalone BispectrumHarmonicBCC3D + InkDepthWrapper forward/backward & optional checkpoints."""
    m = InkDepthWrapper(BispectrumHarmonicBCC3D(1, 16, 24, 48, 80, 120, exp_r=3), feat_ch=16)
    n_params = sum(p.numel() for p in m.parameters())
    assert 1_000_000 <= n_params <= 1_060_000, f"Unexpected param count: {n_params}"

    x = torch.randn(1, 1, 16, 32, 32, requires_grad=True)
    y = m(x)
    assert y.shape == (1, 1, 32, 32)
    y.pow(2).mean().backward()
    assert x.grad is not None

    ckpt_dir = Path(__file__).resolve().parents[1] / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.pt")):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m.load_state_dict(ck["state_dict"], strict=True)
            print(f"[PASS] Loaded checkpoint strictly: {p.name}")

    print(f"[PASS] Standalone BispectrumHarmonicBCC3D + InkDepthWrapper verified! params={n_params:,}")


if __name__ == "__main__":
    test_clebsch_gordan_symmetry_invariance()
    test_villa_encoder_decoder_contract()
    test_standalone_ink_model_and_checkpoint()
