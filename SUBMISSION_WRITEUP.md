# Vesuvius Challenge Open-Source Progress Prize Submission Write-Up

## Title
**BispectrumHarmonicBCC3D: 14-Face Kelvin-BCC Clebsch–Gordan Bispectrum 3D Architecture for Cross-Scroll Ink Detection (Drop-In `ScrollPrize/villa` Backbone)**

## Links
- **Open-Source Repository (Code, Pretrained Checkpoints, 1-Command Inference, Benchmarks):** https://github.com/bliyscom/vesuvius
- **`ScrollPrize/villa` Integration Pull Request:** https://github.com/ScrollPrize/villa/pull/2990
- **License:** MIT

## Executive Summary (Copy-Paste for `scrollprize.org/prizes` Form)
We release **`BispectrumHarmonicBCC3D`**, an open-source, self-contained 3D neural architecture (and drop-in `ScrollPrize/villa` `NetworkFromConfig` encoder/decoder backbone) built from the physical geometry of carbonized Herculaneum papyrus scrolls.

Instead of standard Simple-Cubic $3\times 3\times 3$ convolutions — whose distant $\sqrt{3}$ corners bridge adjacent papyrus wraps and whose Cartesian filters overfit scroll-specific fiber angles — our operator operates on **Lord Kelvin's 14-face Body-Centered Cubic (BCC) Voronoi lattice** with:
1. **Nonlinear staggered half-voxel hexagonal dual-sublattice bounces** ($A \to \mathrm{GELU}(\mathrm{GN}(B)) \to A$) modulated by the **$\ell=3$ octahedral saddle harmonic** $Y_{3,-2} = 3\sqrt{3}\,u_x u_y u_z$ (nonzero exclusively on Kelvin's 8 hexagonal Voronoi faces, capturing sub-voxel ink-crackle corners).
2. **8 exact $SO(2) \times \mathbb{Z}_2$ multipole & Clebsch–Gordan bispectrum invariants** ($\ell=1 \otimes \ell=2 \to \ell=0$) extracted with **zero extra convolutions** from the orthonormal 9-SH Kelvin-BCC projection, verified to `< 1e-5` machine precision under 90° rotations and $Z$-normal inversions. These explicitly decouple Greek ink strokes crossing papyrus fibers from bare fiber ridges at any angle.
3. **Multi-scale Stratified Papyrus-Manifold Contrast Gating** (`depth-column anomaly` + `in-slice spatial contrast`) canceling scroll-to-scroll CT exposure and thickness drift.
4. **4-stage pyramid + dual 1D-RoPE Depth-Normal Attention**, matching official `MedNeXt-3D` parameter count (`1.04M` vs `1.03M`) and using `160K` fewer parameters than canonical `ResNet3D-FPN` (`1.20M`).

### Key Verified Results (Real 2026 AWS Open Data Herculaneum Scrolls, 3 Seeds `42, 43, 44`, Strictly Apples-to-Apples)
1. **Held-Out `PHercParis4` Segments (5 Train vs 3 Unseen Test Segments):**
   - Beats official `ScrollPrize/villa` **`MedNeXt3D`** on **15 / 15 seed-metric comparisons**:
     - **F0.5:** `0.7876 ± 0.0021` vs `0.7710` (`+1.66 pts`, two-sided paired $p = 0.0115$)
     - **F0.5\*:** `0.7976 ± 0.0024` vs `0.7816` (`+1.60 pts`, $p = 0.0243$)
     - **PR-AUC:** `0.8314 ± 0.0059` vs `0.8210` (`+1.04 pts`, $p = 0.0179$)
     - **ROC-AUC:** `0.8800 ± 0.0017` vs `0.8618` (`+1.82 pts`, **$p = 0.00035$**)
     - **Dice:** `0.7606 ± 0.0047` vs `0.7402` (`+2.04 pts`)
   - Beats canonical **`ResNet3D-FPN`** by **`+2.73 pts` F0.5 / `+2.50 pts` AP / `+1.89 pts` ROC-AUC** with **6× lower seed variance** and 160K fewer parameters.
2. **4-Scroll True Zero-Shot Cross-Scroll Generalization (Train: `PHercParis4 + PHerc0841 + PHerc0139` -> Test: Completely Unseen Scroll `PHerc1667`):**
   - **Zero-Shot `PHerc1667`:** `0.4527 F0.5 / 0.4489 AP / 0.5919 ROC-AUC` vs `MedNeXt3D` (`0.4376 / 0.4349 / 0.5740`, `+1.79 pts` AUC, 3/3 seed wins) and `ResNet3D-FPN` (`0.4448 / 0.4415 / 0.5828`).
   - **Multi-Scroll `PHercParis4`:** `0.7085 F0.5 / 0.7580 AP / 0.8269 ROC-AUC` vs `MedNeXt3D` (`0.6743 / 0.7278 / 0.7954`, **`+3.42 pts` F0.5**) and `ResNet3D-FPN` (`0.6621 / 0.7006 / 0.7820`, **`+4.64 pts` F0.5**, $p = 0.0333$ AUC).
   - **Visual `512×512` `PHerc1667/w018` Greek-letter mosaic:** `AUC = 0.617` vs `0.595` (`MedNeXt3D`) and `0.542` (`ResNet3D-FPN`), clearly eliminating background papyrus-fiber streaking.
3. **Practical Discovery for Multi-Scroll Training:** We also documented mixed surface-normal orientations across unwrapped segments even within the same scroll (`PHerc0139` has both `-Z` and `+Z` segments; `PHerc1667` is `-Z`), showing that canonical `+Z` recto alignment + per-tile Z-score normalization boosts cross-scroll convergence by `>20` F0.5 points over naive random Z-flip.

---

## Ready-to-Post Vesuvius Discord Community Post (`#ink-detection` / `#progress-prizes`)

> **Open-Source Release + `ScrollPrize/villa` PR: `BispectrumHarmonicBCC3D` — Physics-Guided 14-Face Kelvin-BCC Backbone for Cross-Scroll Ink Detection**
>
> Hey everyone! I've open-sourced **`BispectrumHarmonicBCC3D`** (MIT license, pretrained weights + drop-in `ScrollPrize/villa` `NetworkFromConfig` encoder/decoder wrapper):
> 👉 **Repo & Pretrained Weights:** https://github.com/bliyscom/vesuvius
>
> **Core geometric idea:** Instead of Simple-Cubic 3×3×3 kernels that bridge adjacent wraps and overfit local fiber angles, we use Lord Kelvin's 14-face BCC Voronoi lattice with:
> - Nonlinear staggered half-voxel hexagonal bounces ($A \to B \to A$) using the $\ell=3$ octahedral saddle mode $Y_{3,-2}$ (nonzero *only* on Kelvin's 8 hex faces),
> - 8 exact $SO(2)\times\mathbb{Z}_2$ Clebsch–Gordan bispectrum invariants ($\ell=1 \otimes \ell=2 \to \ell=0$, zero extra convs!) that decouple Greek strokes from papyrus fibers at any angle,
> - Multi-scale stratified depth-anomaly + spatial contrast gating + dual 1D-RoPE depth attention (~1.04M params).
>
> **3-Seed Apples-to-Apples Benchmarks on Public 2026 AWS S3 Scrolls:**
> - **`PHercParis4` (3 unseen test segments):** `0.7876 F0.5 / 0.8800 ROC-AUC` vs `MedNeXt-3D` (`0.7710 / 0.8618`, **15/15 seed-metric wins**, $p = 0.00035$ AUC, $p = 0.0115$ F0.5) & `ResNet3D-FPN` (`0.7603 / 0.8611`).
> - **4-Scroll Zero-Shot `PHerc1667` (`Paris4+0841+0139 -> unseen 1667`):** `0.4527 F0.5 / 0.5919 AUC` vs `MedNeXt-3D` (`0.4376 / 0.5740`) & `ResNet3D-FPN` (`0.4448 / 0.5828`), plus `+3.42` F0.5 on multi-scroll `PHercParis4`.
>
> Would love feedback from anyone testing it on other scrolls or inside `villa`! *(attach `assets/cross_scroll_greek_letters.png`)*
