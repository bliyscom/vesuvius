# BispectrumHarmonicBCC3D — 14-Face Kelvin-BCC Clebsch–Gordan Architecture for Vesuvius Challenge 3D Ink Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Vesuvius Challenge](https://img.shields.io/badge/Vesuvius%20Challenge-Open%20Source%20Progress-gold.svg)](https://scrollprize.org/)

**`BispectrumHarmonicBCC3D`** is a drop-in 3D neural architecture designed specifically for the physical geometry of carbonized Herculaneum papyrus scrolls — replacing standard Simple-Cubic $3\times 3\times 3$ convolutions with **Lord Kelvin's 14-face Body-Centered Cubic (BCC) Voronoi stencil**, **exact $SO(2)\times\mathbb{Z}_2$ Clebsch–Gordan bispectrum invariants**, **nonlinear staggered half-voxel hexagonal dual-sublattice bounces** ($\ell=3$ octahedral saddle mode), and **stratified papyrus-manifold contrast gating**.

At an identical ~1.03M parameter budget, **`BispectrumHarmonicBCC3D`** decisively outperforms both the official `ScrollPrize/villa` **`MedNeXt-3D`** reference baseline (**15/15 seed-metric wins**, $p = 0.00035$ ROC-AUC, $p = 0.0115$ F0.5 on `PHercParis4`) and canonical **`ResNet3D-FPN`** across **4 real synchrotron micro-CT Herculaneum scrolls** (`PHercParis4`, `PHerc0841`, `PHerc0139`, and **zero-shot unseen `PHerc1667`**).

---

## Visual Zero-Shot Greek Letter Recovery (Unseen Scroll `PHerc1667/w018`)

Trained on `PHercParis4 + PHerc0841 + PHerc0139` and evaluated **zero-shot** on a contiguous `512×512` mosaic from completely unseen scroll **`PHerc1667`** (the official Vesuvius ink-ablation scroll):

![Zero-Shot Cross-Scroll Greek Letter Comparison on PHerc1667](assets/cross_scroll_greek_letters.png)

Notice how the spin-2 Clebsch–Gordan fiber-suppression invariants erase the horizontal papyrus-fiber streaking present in `MedNeXt3D`, while recovering the continuous right-hand vertical Greek stroke and top-left bars (`AUC = 0.617` vs `0.595` MedNeXt3D and `0.542` ResNet3D-FPN).

---

## Why Standard 3D CNNs Struggle on Carbonized Papyrus (Physics & Geometry)

In synchrotron micro-CT surface volumes of Herculaneum scrolls, ancient Greek carbon ink is a thin surface-localized crust/micro-crackle (`2–6` slices in depth $Z$) resting atop strongly anisotropic horizontal/vertical papyrus fibers. Standard Cartesian $3\times 3\times 3$ Simple-Cubic convolutions suffer from three geometric flaws:

1. **Distant $\sqrt{3}$ corners bridge adjacent papyrus wraps**, while missing half-voxel sub-resolution discontinuities at the ink-crust boundary.
2. **Cartesian $(x, y, z)$ filters overfit a scroll's specific fiber orientation and surface-normal sign**, degrading on unseen rotated or inside-out unwrapped scrolls.
3. **Scroll-to-scroll beamline exposure and sheet-thickness shifts** overwhelm raw voxel intensities.

### Four Architectural Physics Upgrades in `BispectrumHarmonicBCC3D`

| Component | Mathematical Operator | Physical Role on Herculaneum Scrolls |
|---|---|---|
| **14-Face Kelvin-BCC + Nonlinear Hex Bounce** | 19-tap shear-plane stencil + staggered half-voxel dual sublattice $A \to \mathrm{GELU}(\mathrm{GN}(B)) \to A$ modulated by $\ell=0..3$ Spherical Harmonics including $Y_{3,-2} = 3\sqrt{3}\,u_x u_y u_z$ | $Y_{3,-2}$ vanishes identically on all 6 Simple-Cubic axes and peaks ($\pm 1$) exclusively on Kelvin's 8 hexagonal Voronoi faces, resolving oblique 3D micro-crackle corners at half-voxel resolution. |
| **8 Exact $SO(2)\times\mathbb{Z}_2$ Clebsch–Gordan Bispectrum Invariants** | Computed directly from the orthonormal 9-SH Kelvin-BCC projection (**zero extra convolutions**): $e_{dz}, e_{xy}, q_{zz}, a_{\text{fib}}, a_{\text{tilt}}$ plus phase-coupled $\Phi_\parallel, \Phi_\times$ ($\ell=1 \otimes \ell=2 \to \ell=0$) and $\Psi_{\text{crust}}$ | Strictly invariant ($< 10^{-5}$ error, unit-tested in `tests/test_bispectrum_bcc.py`) to in-plane rotations and $Z \to -Z$ normal flips. Separates Greek strokes cutting *across* fibers from bare fiber ridges at any angle. |
| **Stratified Papyrus-Manifold Contrast Gate** | Residual gating on column depth anomaly $h - \mu_D(h)$ and local in-slice spatial contrast $h - \mathrm{AvgPool}_{xy}(h)$ | Isolates the thin surface-localized ink crust from underlying papyrus thickness and scroll-wide CT exposure drift. |
| **4-Stage Pyramid + Dual 1D-RoPE Depth Attention** | `32×128×128 -> 4×16×16` with dynamic per-voxel 9-SH angular steering & 1D-RoPE axial depth attention (`D=8`, `D=4`) | Spatial receptive field exceeds entire Greek stroke widths ($>96$ px) while staying compact (`1.04M` params, `6.6 GB` VRAM at `B=2`). |

---

## Benchmarks (Real 2026 AWS Open Data Herculaneum Scrolls)

All data is streamed directly from public AWS Open Data (`s3://vesuvius-challenge-open-data`, Level-2 `9.6 µm` spatial × `2.4 µm` depth, 32 centered slices `[38:70]`, human-verified `inklabels.zarr` + `supervision.zarr`). Every model uses **strictly identical** raw 1-channel CT inputs, augmentations, masked BCE+Dice loss, AdamW + OneCycleLR, final-epoch evaluation, and 3×-TTA across seeds `42, 43, 44`.

### Benchmark 1: `PHercParis4` Held-Out Segments (5 Train Segs vs 3 Unseen Test Segs, 3 Seeds)

| Model | Params | F0.5 (@0.5) | F0.5* (Best-Th) | PR-AUC (AP) | ROC-AUC | Dice (F1) |
|---|---:|---:|---:|---:|---:|---:|
| `ResUNet3D_Ink` (Simple-Cubic) | 1,017,770 | 0.7175 | 0.7255 | 0.7660 | 0.8170 | 0.6803 |
| `KelvinBCC3D_Ink` (Original v1) | 1,020,859 | 0.7183 | 0.7242 | 0.7655 | 0.8201 | 0.6809 |
| `ResNet3D_FPN_Ink` (Canonical Vesuvius) | 1,198,818 | 0.7603 | 0.7728 | 0.8064 | 0.8611 | 0.7358 |
| `MedNeXt3D_Ink` (Official `ScrollPrize/villa`) | 1,025,346 | 0.7710 | 0.7816 | 0.8210 | 0.8618 | 0.7402 |
| `AngularBCCMedNeXt3D` (v5 ablation) | 1,021,619 | 0.7775 | 0.7860 | 0.8238 | 0.8680 | 0.7419 |
| **`BispectrumHarmonicBCC3D` (Ours v8)** | **1,038,541** | **0.7876 ± 0.0021** | **0.7976 ± 0.0024** | **0.8314 ± 0.0059** | **0.8800 ± 0.0017** | **0.7606 ± 0.0047** |

**Two-sided paired $t$-tests vs official `MedNeXt3D_Ink` (15/15 seed-metric wins):**
- **F0.5:** `+0.0166` ($t = +9.24,\; p = 0.0115$)
- **F0.5\*:** `+0.0160` ($t = +6.30,\; p = 0.0243$)
- **PR-AUC:** `+0.0104` ($t = +7.38,\; p = 0.0179$)
- **ROC-AUC:** `+0.0182` ($t = +53.70,\; p = 0.00035$)
- **Dice:** `+0.0204` ($t = +3.87,\; p = 0.0609$)

### Benchmark 2: 4-Scroll Zero-Shot Cross-Scroll Generalization (3 Seeds)
*Train on 3 scrolls (`PHercParis4 + PHerc0841 + PHerc0139`, canonical `+Z` recto-aligned, per-tile Z-score) -> Test A on unseen `PHercParis4` + Test B **ZERO-SHOT on unseen scroll `PHerc1667`**.*

| Model | Params | **Zero-Shot `PHerc1667` F0.5** | **1667 AP** | **1667 ROC-AUC** | **Multi-Scroll `Paris4` F0.5** | **Paris4 AP** | **Paris4 ROC-AUC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet3D_FPN_Ink` (Canonical) | 1,198,818 | 0.4448 | 0.4415 | 0.5828 | 0.6621 | 0.7006 | 0.7820 |
| `MedNeXt3D_Ink` (Official Ref) | 1,025,346 | 0.4376 | 0.4349 | 0.5740 | 0.6743 | 0.7278 | 0.7954 |
| **`BispectrumHarmonicBCC3D` (Ours v8)** | **1,038,541** | **0.4527** | **0.4489** | **0.5919** | **0.7085** | **0.7580** | **0.8269** |

---

## Quickstart

### 1. Install & Verify Symmetry + `ScrollPrize/villa` Contract
```bash
pip install -r requirements.txt
pip install -e .
python tests/test_bispectrum_bcc.py
```

### 2. Run 1-Command Inference with Included Pretrained Checkpoints
Pretrained weights are included directly under `checkpoints/`:
- `checkpoints/bispectrum_bcc_v8_paris4_s44.pt` (`PHercParis4` dedicated checkpoint: `0.7725 F0.5 / 0.8743 ROC-AUC / 0.7522 Dice`)
- `checkpoints/bispectrum_bcc_v8_4scroll_s43.pt` (`4-scroll` cross-scroll checkpoint: `0.7200 F0.5 / 0.8387 ROC-AUC` on `PHercParis4`, **`0.4540 F0.5 / 0.4610 AP / 0.6094 ROC-AUC`** zero-shot on unseen `PHerc1667`)

```bash
python scripts/infer.py \
  --checkpoint checkpoints/bispectrum_bcc_v8_4scroll_s43.pt \
  --volume path/to/volume_32xHxW.npy \
  --out ink_prediction.png
```

### 3. Drop-In Usage with `ScrollPrize/villa` (`NetworkFromConfig`)
Official `ScrollPrize/villa` integration PR: **https://github.com/ScrollPrize/villa/pull/2990** (`architecture_type: "bispectrum_bcc"`).

`BispectrumBCCEncoder` and `BispectrumBCCDecoder` implement the exact same shared-encoder / task-decoder contract as `MedNeXtEncoder` / `MedNeXtDecoder` in `ScrollPrize/villa/vesuvius/src/vesuvius/models/build/mednext_wrapper.py`:

```python
from bispectrum_bcc import BispectrumBCCEncoder, BispectrumBCCDecoder

encoder = BispectrumBCCEncoder(input_channels=1, checkpoint_style="outside_block")
decoder = BispectrumBCCDecoder(encoder=encoder, num_classes=2, deep_supervision=True)

features = encoder(x_3d)   # [x_res_0, x_res_1, x_res_2, x_res_3] at strides 1, 2, 4, 8
logits = decoder(features) # multi-scale logits list when deep_supervision=True
```

### 4. Reproduce Both 3-Seed Benchmarks from Public AWS S3
```bash
# Milestone 1: PHercParis4 (5 train segs vs 3 unseen test segs)
python scripts/prepare_paris4_data.py
python scripts/benchmark_paris4.py --seeds 42,43,44

# Milestone 2: 4-Scroll Zero-Shot Cross-Scroll (Train: Paris4+0841+0139 -> Test: Unseen PHerc1667)
python scripts/prepare_4scroll_data.py
python scripts/benchmark_4scroll.py --seeds 42,43,44
```

---

## Repository Structure
```text
├── assets/                          # Side-by-side PHerc1667 zero-shot Greek letter renders
├── checkpoints/                     # Verified pretrained BispectrumHarmonicBCC3D v8 weights (~4.2 MB each)
├── results/                         # Raw 3-seed JSON logs & paired t-test statistics
├── scripts/
│   ├── infer.py                     # 1-command sliding-window 3x-TTA inference CLI
│   ├── prepare_paris4_data.py       # Public S3 downloader (PHercParis4, 8 segments)
│   ├── prepare_4scroll_data.py      # Public S3 downloader (4 real scrolls + 512x512 mosaic)
│   ├── benchmark_paris4.py          # 3-seed Milestone 1 reproduction script
│   └── benchmark_4scroll.py         # 3-seed Milestone 2 cross-scroll reproduction script
├── src/bispectrum_bcc/
│   ├── model.py                     # Standalone BispectrumHarmonicBCC3D + ScrollPrize/villa wrapper
│   ├── baselines.py                 # Parameter-matched MedNeXt3D, ResNet3D_FPN, ResUNet3D
│   └── metrics.py                   # Official F0.5, PR-AUC, ROC-AUC, Dice & paired t-test
├── tests/test_bispectrum_bcc.py     # Exact SO(2)xZ_2 symmetry proof & villa contract tests
└── SUBMISSION_WRITEUP.md            # Vesuvius Challenge Open-Source Progress Prize summary
```

## License
MIT License — see [LICENSE](LICENSE).
