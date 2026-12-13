"""
BispectrumHarmonicBCC3D (v8) & ScrollPrize/villa Drop-In Wrapper
================================================================
Self-contained PyTorch implementation (zero external dependencies beyond torch):
  - `BispectrumHarmonicBCC3D`: 4-stage 14-face Kelvin-BCC 3D U-Net with exact
    SO(2) x Z_2 Clebsch-Gordan l=1 x l=2 -> l=0 bispectrum invariants, nonlinear
    staggered half-voxel hexagonal dual-sublattice bounce (l=3 octahedral saddle
    harmonic Y_{3,-2}), multi-scale stratified papyrus-manifold contrast gating,
    dynamic per-voxel 9-SH angular steering, and dual 1D-RoPE depth attention.
  - `InkDepthWrapper`: Shared 3D->2D depth-attention + max-pool readout for ink detection.
  - `BispectrumBCCEncoder` & `BispectrumBCCDecoder`: Drop-in replacements for
    `MedNeXtEncoder` / `MedNeXtDecoder` in `ScrollPrize/villa` (`NetworkFromConfig`).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


# --------------------------------------------------------------------------------------
# Spherical-Harmonic Bases on Lord Kelvin's 14-Face BCC Voronoi Cell
# --------------------------------------------------------------------------------------

def _eval_sh10(dz: float, dy: float, dx: float) -> list[float]:
    """
    10 Real Spherical Harmonics on unit direction (dz, dy, dx):
      0:    l=0 monopole (1)
      1:    l=1, m=0  normal dipole (u_z)
      2,3:  l=1, |m|=1 in-plane dipole (u_y, u_x)
      4:    l=2, m=0  normal sheet quadrupole (3u_z^2 - 1)
      5,6:  l=2, |m|=2 in-plane spin-2 fiber quadrupole (u_x^2 - u_y^2, 2 u_x u_y)
      7,8:  l=2, |m|=1 oblique tilt quadrupole (u_x u_z, u_y u_z)
      9:    l=3, m=-2 octahedral saddle (3*sqrt(3)*u_x*u_y*u_z — nonzero ONLY on 8 hex faces!)
    """
    r = math.sqrt(dz * dz + dy * dy + dx * dx)
    if r < 1e-8:
        return [1.0] + [0.0] * 9
    uz, uy, ux = dz / r, dy / r, dx / r
    s3 = math.sqrt(3.0)
    s5 = math.sqrt(5.0)
    s15 = math.sqrt(15.0)
    return [
        1.0,
        s3 * uz,
        s3 * uy,
        s3 * ux,
        0.5 * s5 * (3.0 * uz * uz - 1.0),
        0.5 * s15 * (ux * ux - uy * uy),
        s15 * ux * uy,
        s15 * ux * uz,
        s15 * uy * uz,
        3.0 * s3 * ux * uy * uz,
    ]


def _build_orth19_sh9_basis() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idxs, sh_rows = [], []
    for iz, dz in enumerate((-1, 0, 1)):
        for iy, dy in enumerate((-1, 0, 1)):
            for ix, dx in enumerate((-1, 0, 1)):
                if abs(dz) + abs(dy) + abs(dx) <= 2:
                    idxs.append(iz * 9 + iy * 3 + ix)
                    sh_rows.append(_eval_sh10(float(dz), float(dy), float(dx))[:9])
    idx_t = torch.tensor(idxs, dtype=torch.long)
    sh_t = torch.tensor(sh_rows, dtype=torch.float32).T  # (9, 19)
    sh_unit = sh_t / (sh_t.norm(dim=1, keepdim=True) + 1e-8)
    k27 = torch.zeros((9, 27), dtype=torch.float32)
    k27[:, idx_t] = sh_unit
    return idx_t, sh_t, k27.view(9, 1, 3, 3, 3)


def _build_hex8_sh10_basis() -> torch.Tensor:
    sh = torch.zeros((10, 2, 2, 2), dtype=torch.float32)
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                sh[:, oz, oy, ox] = torch.tensor(_eval_sh10(oz - 0.5, oy - 0.5, ox - 0.5))
    return sh


# --------------------------------------------------------------------------------------
# Core Physics Operators
# --------------------------------------------------------------------------------------

def _apply_rope_1d(x: torch.Tensor, base: float = 100.0) -> torch.Tensor:
    L, Dh = x.shape[-2], x.shape[-1]
    half = Dh // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    pos = torch.arange(L, device=x.device, dtype=x.dtype)
    angles = torch.outer(pos, freqs)
    cos = angles.cos().view(*([1] * (x.ndim - 2)), L, half)
    sin = angles.sin().view(*([1] * (x.ndim - 2)), L, half)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PreNormAxialD(nn.Module):
    """Amplitude-preserving Pre-Norm 1D-RoPE Depth-Normal Attention."""

    def __init__(self, c: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = c // num_heads
        self.norm = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, c * 3)
        self.proj = nn.Linear(c, c)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Expects (B, C, H, W, D) — matches checkpoint state_dict layout
        B, C, nx, ny, nz = h.shape
        x = h.permute(0, 2, 3, 4, 1)
        u = self.norm(x).reshape(B * nx * ny, nz, C)
        qkv = self.qkv(u).reshape(B * nx * ny, nz, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope_1d(q.transpose(1, 2))
        k = _apply_rope_1d(k.transpose(1, 2))
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = self.proj(out.transpose(1, 2).reshape(B * nx * ny, nz, C))
        res = x + self.gamma * out.reshape(B, nx, ny, nz, C)
        return res.permute(0, 4, 1, 2, 3)


class StratifiedContrast3D(nn.Module):
    """Papyrus-manifold depth-column anomaly + local in-slice spatial contrast gate."""

    def __init__(self, c: int, k_spatial: int = 7):
        super().__init__()
        self.k_spatial = k_spatial
        self.pad = k_spatial // 2
        self.proj = nn.Sequential(
            nn.Conv3d(c * 2, c, kernel_size=1),
            nn.GroupNorm(min(8, c), c),
            nn.GELU(),
            nn.Conv3d(c, c, kernel_size=1),
        )
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d_anom = x - x.mean(dim=2, keepdim=True)
        s_bg = F.avg_pool3d(
            x,
            kernel_size=(1, self.k_spatial, self.k_spatial),
            stride=1,
            padding=(0, self.pad, self.pad),
            count_include_pad=False,
        )
        return x + self.gamma * self.proj(torch.cat([d_anom, x - s_bg], dim=1))


class BispectrumMultipoleInvariants3D(nn.Module):
    """
    8 exact SO(2) x Z_2 multipole & Clebsch-Gordan bispectrum invariants on the 19-tap BCC plane:
      (1) e_dz      = |Y_{1,0}|                        : Z-flip-invariant normal ink-crust jump
      (2) e_xy      = sqrt(g_x^2 + g_y^2)              : SO(2)-invariant in-plane stroke edge
      (3) q_zz      = Y_{2,0}                          : normal sheet-vs-crust curvature
      (4) a_fib     = sqrt(q_x2y2^2 + q_xy^2)          : spin-2 papyrus fiber coherence
      (5) a_tilt    = sqrt(q_xz^2 + q_yz^2)            : oblique sheet-tilt energy
      (6) phi_par   = ((g_x^2-g_y^2)*q_x2y2 + 2*g_x*g_y*q_xy) / (||g_xy||^2 + 0.1)
      (7) phi_cross = ((g_x^2-g_y^2)*q_xy   - 2*g_x*g_y*q_x2y2) / (||g_xy||^2 + 0.1)
      (8) psi_crust = g_z * (g_x*q_xz + g_y*q_yz) / (||g_xy|| * ||q_tilt|| + 0.1)
    """

    def __init__(self, c: int, sh_bank: torch.Tensor):
        super().__init__()
        self.cs = max(4, c // 4)
        self.reduce = nn.Conv3d(c, self.cs, kernel_size=1, bias=False)
        self.register_buffer("sh_bank", sh_bank.repeat(self.cs, 1, 1, 1, 1))
        self.fuse = nn.Sequential(
            nn.GroupNorm(8, self.cs * 8),
            nn.Conv3d(self.cs * 8, c, kernel_size=1),
        )
        self.scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.15))

    def extract_invariants(self, xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B, _, D, H, W = xs.shape
        sh = F.conv3d(xs, self.sh_bank, padding=1, groups=self.cs).view(B, self.cs, 9, D, H, W)
        gz, gy, gx = sh[:, :, 1], sh[:, :, 2], sh[:, :, 3]
        q_zz, q_x2y2, q_xy = sh[:, :, 4], sh[:, :, 5], sh[:, :, 6]
        q_xz, q_yz = sh[:, :, 7], sh[:, :, 8]

        g_xy2 = gx * gx + gy * gy
        e_dz = torch.sqrt(gz * gz + 1e-6)
        e_xy = torch.sqrt(g_xy2 + 1e-6)
        a_fib = torch.sqrt(q_x2y2 * q_x2y2 + q_xy * q_xy + 1e-6)
        a_tilt = torch.sqrt(q_xz * q_xz + q_yz * q_yz + 1e-6)

        g2_c, g2_s = gx * gx - gy * gy, 2.0 * gx * gy
        inv_g2 = 1.0 / (g_xy2 + 0.1)
        phi_par = (g2_c * q_x2y2 + g2_s * q_xy) * inv_g2
        phi_cross = (g2_c * q_xy - g2_s * q_x2y2) * inv_g2
        psi_crust = gz * (gx * q_xz + gy * q_yz) / (e_xy * a_tilt + 0.1)
        return (e_dz, e_xy, q_zz, a_fib, a_tilt, phi_par, phi_cross, psi_crust)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = self.reduce(x)
        inv = torch.cat(self.extract_invariants(xs), dim=1)
        return self.scale * self.fuse(inv)


class BispectrumHarmonicBCCConv(nn.Module):
    def __init__(self, c: int, dynamic: bool = False, use_invariants: bool = True, group_size: int = 8):
        super().__init__()
        self.c = c
        self.dynamic = dynamic
        self.group_size = min(group_size, c)
        assert c % self.group_size == 0
        self.n_groups = c // self.group_size

        idx_19, sh_19, sh_bank = _build_orth19_sh9_basis()
        self.register_buffer("idx_19", idx_19)
        self.register_buffer("sh_19", sh_19)
        self.register_buffer("sh_hex10", _build_hex8_sh10_basis())

        self.w_orth_19 = nn.Parameter(torch.empty(c, 19))
        self.w_hex_ab = nn.Parameter(torch.empty(c, 2, 2, 2))
        self.w_hex_ba = nn.Parameter(torch.empty(c, 2, 2, 2))
        self.norm_b = nn.GroupNorm(min(8, c), c)
        self.bias = nn.Parameter(torch.zeros(c))
        self.w_orth_scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.71))
        self.w_hex_scale = nn.Parameter(torch.full((1, c, 1, 1, 1), 0.71))

        nn.init.uniform_(self.w_orth_19, -1.0 / math.sqrt(19), 1.0 / math.sqrt(19))
        nn.init.uniform_(self.w_hex_ab, -1.0 / math.sqrt(8), 1.0 / math.sqrt(8))
        nn.init.uniform_(self.w_hex_ba, -1.0 / math.sqrt(8), 1.0 / math.sqrt(8))

        self.ang_coeff = nn.Parameter(torch.zeros(c, 10))
        self.ang_coeff.data[:, 0] = 1.0
        nn.init.normal_(self.ang_coeff.data[:, 1:], std=0.05)

        self.multipole = BispectrumMultipoleInvariants3D(c, sh_bank) if use_invariants else None

        if dynamic:
            self.dir_gate = nn.Sequential(
                nn.Conv3d(c, max(8, c // 4), kernel_size=1),
                nn.GELU(),
                nn.Conv3d(max(8, c // 4), self.n_groups * 9, kernel_size=1),
            )
            nn.init.normal_(self.dir_gate[2].weight, std=0.02)
            nn.init.zeros_(self.dir_gate[2].bias)
            self.register_buffer("sh_init_bias", torch.tensor([1.0] + [0.0] * 8).view(1, 1, 1, 9, 1, 1, 1))

    def _nonlinear_hex_bounce(self, x: torch.Tensor) -> torch.Tensor:
        C = self.c
        ang_h = torch.einsum("cm,mzyx->czyx", self.ang_coeff, self.sh_hex10)
        w_ab = (self.w_hex_ab * ang_h).unsqueeze(1)
        w_ba = (self.w_hex_ba * ang_h).unsqueeze(1)
        hb = F.conv3d(F.pad(x, (0, 1, 0, 1, 0, 1), mode="replicate"), w_ab, padding=0, groups=C)
        hb = F.gelu(self.norm_b(hb))
        return F.conv3d(F.pad(hb, (1, 0, 1, 0, 1, 0), mode="replicate"), w_ba, padding=0, groups=C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        hex_out = self._nonlinear_hex_bounce(x)
        inv_out = self.multipole(x) if self.multipole is not None else 0.0

        if not self.dynamic:
            w19 = self.w_orth_19 * torch.matmul(self.ang_coeff[:, :9], self.sh_19)
            w27 = w19.new_zeros(C, 27)
            w27[:, self.idx_19] = w19
            orth = F.conv3d(x, w27.view(C, 1, 3, 3, 3), padding=1, groups=C)
            return self.w_orth_scale * orth + self.w_hex_scale * hex_out + inv_out + self.bias.view(1, C, 1, 1, 1)

        raw_alpha = self.dir_gate(x).view(B, self.n_groups, 1, 9, D, H, W)
        alpha = self.sh_init_bias + 0.75 * torch.tanh(raw_alpha)
        w19_sh = self.w_orth_19[:, None, :] * self.sh_19[None, :, :]
        w27_sh = w19_sh.new_zeros(C, 9, 27)
        w27_sh[:, :, self.idx_19] = w19_sh
        sh9 = F.conv3d(x, w27_sh.view(C * 9, 1, 3, 3, 3), padding=1, groups=C).view(B, C, 9, D, H, W)
        steered = (sh9.view(B, self.n_groups, self.group_size, 9, D, H, W) * alpha).sum(dim=3).reshape(B, C, D, H, W)
        return self.w_orth_scale * steered + self.w_hex_scale * hex_out + inv_out + self.bias.view(1, C, 1, 1, 1)


class BispectrumHarmonicBCCBlock3D(nn.Module):
    def __init__(
        self,
        c: int,
        exp_r: int = 3,
        dynamic: bool = False,
        use_invariants: bool = True,
        use_ckpt: bool = False,
        grn: bool = True,
    ):
        super().__init__()
        self.dw_bcc = BispectrumHarmonicBCCConv(c, dynamic=dynamic, use_invariants=use_invariants, group_size=8)
        self.norm = nn.GroupNorm(min(8, c), c)
        self.pw1 = nn.Conv3d(c, c * exp_r, kernel_size=1)
        self.pw2 = nn.Conv3d(c * exp_r, c, kernel_size=1)
        self.grn = grn
        if grn:
            self.grn_gamma = nn.Parameter(torch.zeros(1, c * exp_r, 1, 1, 1))
            self.grn_beta = nn.Parameter(torch.zeros(1, c * exp_r, 1, 1, 1))
        self.use_ckpt = use_ckpt

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw_bcc(x))
        h = F.gelu(self.pw1(h))
        if self.grn:
            gx = torch.linalg.vector_norm(h, ord=2, dim=(2, 3, 4), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            h = h + self.grn_gamma * (h * nx) + self.grn_beta
        return x + self.pw2(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_ckpt and self.training and x.requires_grad:
            return cp.checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


# --------------------------------------------------------------------------------------
# Standalone Benchmark Architecture & 3D->2D Ink Readout
# --------------------------------------------------------------------------------------

class BispectrumHarmonicBCC3D(nn.Module):
    """4-Stage Multi-Scale Clebsch-Gordan Bispectrum Kelvin-BCC 3D U-Net (~1.03M params)."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 16,
        c1: int = 24,
        c2: int = 48,
        c3: int = 80,
        c4: int = 120,
        exp_r: int = 3,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, c1, kernel_size=3, padding=1),
            StratifiedContrast3D(c1, k_spatial=7),
        )
        self.enc1 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c1, exp_r=exp_r, dynamic=False, use_invariants=True, use_ckpt=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=2, stride=2),
            StratifiedContrast3D(c2, k_spatial=5),
        )
        self.enc2 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c2, exp_r=exp_r, dynamic=False, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c2, exp_r=exp_r, dynamic=False, use_invariants=False, use_ckpt=False),
        )
        self.down2 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c3, exp_r=exp_r, dynamic=True, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c3, exp_r=exp_r, dynamic=False, use_invariants=False, use_ckpt=False),
        )
        self.axial_z8 = PreNormAxialD(c3, num_heads=4)
        self.down3 = nn.Conv3d(c3, c4, kernel_size=2, stride=2)
        self.mid = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c4, exp_r=exp_r, dynamic=True, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c4, exp_r=exp_r, dynamic=True, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c4, exp_r=exp_r, dynamic=True, use_invariants=True, use_ckpt=False),
        )
        self.axial_z4 = PreNormAxialD(c4, num_heads=4)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c3, exp_r=exp_r, dynamic=True, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c3, exp_r=exp_r, dynamic=False, use_invariants=False, use_ckpt=False),
        )
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c2, exp_r=exp_r, dynamic=False, use_invariants=True, use_ckpt=False),
            BispectrumHarmonicBCCBlock3D(c2, exp_r=exp_r, dynamic=False, use_invariants=False, use_ckpt=False),
        )
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            BispectrumHarmonicBCCBlock3D(c1, exp_r=exp_r, dynamic=False, use_invariants=True, use_ckpt=True),
        )
        self.head = nn.Sequential(
            nn.GroupNorm(min(8, c1), c1),
            nn.GELU(),
            nn.Conv3d(c1, out_ch, kernel_size=1),
        )

    def _axial_d(self, layer: PreNormAxialD, h: torch.Tensor) -> torch.Tensor:
        return layer(h.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(self.stem(x))
        h2 = self.enc2(self.down1(h1))
        h3 = self._axial_d(self.axial_z8, self.enc3(self.down2(h2)))
        h4 = self._axial_d(self.axial_z4, self.mid(self.down3(h3)))
        u3 = self.dec3(self.up3(h4) + h3)
        u2 = self.dec2(self.up2(u3) + h2)
        u1 = self.dec1(self.up1(u2) + h1)
        return self.head(u1)


class InkDepthWrapper(nn.Module):
    """Wraps any 3D (B, 1, D, H, W) -> (B, C_out, D, H, W) backbone with Z-invariant depth pooling."""

    def __init__(self, backbone: nn.Module, feat_ch: int = 16):
        super().__init__()
        self.backbone = backbone
        self.depth_gate = nn.Conv3d(feat_ch, 1, kernel_size=1)
        self.head2d = nn.Sequential(
            nn.Conv2d(feat_ch * 2, feat_ch, kernel_size=3, padding=1),
            nn.GroupNorm(4, feat_ch),
            nn.GELU(),
            nn.Conv2d(feat_ch, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f3d = self.backbone(x)
        w = torch.softmax(self.depth_gate(f3d), dim=2)
        f_att = (f3d * w).sum(dim=2)
        f_max = f3d.max(dim=2).values
        return self.head2d(torch.cat([f_att, f_max], dim=1))


# --------------------------------------------------------------------------------------
# ScrollPrize/villa NetworkFromConfig Compatible Encoder & Decoder
# --------------------------------------------------------------------------------------

class BispectrumBCCEncoder(nn.Module):
    """Drop-in replacement for `MedNeXtEncoder` in `ScrollPrize/villa` (`NetworkFromConfig`)."""

    def __init__(
        self,
        *,
        input_channels: int = 1,
        channels: Sequence[int] = (24, 48, 80, 120),
        exp_r: Sequence[int] = (3, 3, 3, 3, 3, 3, 3),
        block_counts: Sequence[int] = (1, 2, 2, 3, 2, 2, 1),
        checkpoint_style: str | None = "outside_block",
        grn: bool = True,
    ):
        super().__init__()
        if checkpoint_style not in {None, "outside_block"}:
            raise ValueError(f"Unsupported checkpoint_style {checkpoint_style!r}. Expected None or 'outside_block'.")
        if len(channels) != 4:
            raise ValueError(f"Expected 4 stage channel widths, got {channels}")

        self.outside_block_checkpointing = checkpoint_style == "outside_block"
        self.channels = [int(v) for v in channels]
        self.exp_r = [int(v) for v in exp_r]
        self.block_counts = [int(v) for v in block_counts]
        self.checkpoint_style = checkpoint_style
        self.grn = bool(grn)

        self.ndim = 3
        self.output_channels = list(self.channels)
        self.strides = [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8)]
        self.conv_op = nn.Conv3d
        self.norm_op = nn.GroupNorm
        self.norm_op_kwargs = {"num_groups": 8}
        self.nonlin = nn.GELU
        self.nonlin_kwargs = {}
        self.dropout_op = None
        self.dropout_op_kwargs = None
        self.conv_bias = True
        self.kernel_sizes = [[3, 3, 3] for _ in self.output_channels]

        c1, c2, c3, c4 = self.channels
        b = self.block_counts
        e = self.exp_r

        self.stem = nn.Sequential(
            nn.Conv3d(input_channels, c1, kernel_size=3, padding=1),
            StratifiedContrast3D(c1, k_spatial=7),
        )
        self.enc_block_0 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c1, exp_r=e[0], dynamic=False, use_invariants=(i == 0), grn=self.grn)
            for i in range(b[0])
        ])
        self.down_0 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=2, stride=2),
            StratifiedContrast3D(c2, k_spatial=5),
        )
        self.enc_block_1 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c2, exp_r=e[1], dynamic=False, use_invariants=(i == 0), grn=self.grn)
            for i in range(b[1])
        ])
        self.down_1 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc_block_2 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c3, exp_r=e[2], dynamic=(i == 0), use_invariants=(i == 0), grn=self.grn)
            for i in range(b[2])
        ])
        self.axial_z2 = PreNormAxialD(c3, num_heads=4)
        self.down_2 = nn.Conv3d(c3, c4, kernel_size=2, stride=2)
        self.bottleneck = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c4, exp_r=e[3], dynamic=True, use_invariants=True, grn=self.grn)
            for _ in range(b[3])
        ])
        self.axial_z3 = PreNormAxialD(c4, num_heads=4)

    def _run_seq(self, block: nn.Sequential, x: torch.Tensor, ckpt: bool) -> torch.Tensor:
        if not (ckpt and self.training and x.requires_grad):
            return block(x)
        for layer in block:
            x = cp.checkpoint(layer, x, use_reentrant=False)
        return x

    def _axial_d(self, layer: PreNormAxialD, h: torch.Tensor) -> torch.Tensor:
        return layer(h.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        x_res_0 = self._run_seq(self.enc_block_0, x, ckpt=self.outside_block_checkpointing)
        x = self.down_0(x_res_0)
        x_res_1 = self._run_seq(self.enc_block_1, x, ckpt=False)
        x = self.down_1(x_res_1)
        x_res_2 = self._axial_d(self.axial_z2, self._run_seq(self.enc_block_2, x, ckpt=False))
        x = self.down_2(x_res_2)
        x_res_3 = self._axial_d(self.axial_z3, self._run_seq(self.bottleneck, x, ckpt=False))
        return [x_res_0, x_res_1, x_res_2, x_res_3]


class BispectrumBCCDecoder(nn.Module):
    """Drop-in replacement for `MedNeXtDecoder` in `ScrollPrize/villa` (`NetworkFromConfig`)."""

    def __init__(
        self,
        *,
        encoder: BispectrumBCCEncoder,
        num_classes: int | None,
        deep_supervision: bool = False,
    ):
        super().__init__()
        if num_classes is None and deep_supervision:
            raise ValueError("Shared decoder cannot emit deep supervision outputs without logits heads")
        object.__setattr__(self, "_encoder_ref", encoder)
        self.num_classes = num_classes
        self.do_ds = bool(deep_supervision and num_classes is not None)
        self.outside_block_checkpointing = encoder.outside_block_checkpointing

        c1, c2, c3, c4 = encoder.channels
        b = encoder.block_counts
        e = encoder.exp_r
        grn = encoder.grn

        self.up_2 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec_block_2 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c3, exp_r=e[4], dynamic=(i == 0), use_invariants=(i == 0), grn=grn)
            for i in range(b[4])
        ])
        self.up_1 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec_block_1 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c2, exp_r=e[5], dynamic=False, use_invariants=(i == 0), grn=grn)
            for i in range(b[5])
        ])
        self.up_0 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec_block_0 = nn.Sequential(*[
            BispectrumHarmonicBCCBlock3D(c1, exp_r=e[6], dynamic=False, use_invariants=(i == 0), grn=grn)
            for i in range(b[6])
        ])

        if self.num_classes is None:
            self.out_0 = self.out_1 = self.out_2 = self.out_3 = None
        else:
            self.out_0 = nn.Sequential(nn.GroupNorm(min(8, c1), c1), nn.GELU(), nn.Conv3d(c1, num_classes, 1))
            if self.do_ds:
                self.out_1 = nn.Conv3d(c2, num_classes, 1)
                self.out_2 = nn.Conv3d(c3, num_classes, 1)
                self.out_3 = nn.Conv3d(c4, num_classes, 1)
            else:
                self.out_1 = self.out_2 = self.out_3 = None

    @property
    def encoder(self) -> BispectrumBCCEncoder:
        return self._encoder_ref

    def _run_seq(self, block: nn.Sequential, x: torch.Tensor, ckpt: bool) -> torch.Tensor:
        if not (ckpt and self.training and x.requires_grad):
            return block(x)
        for layer in block:
            x = cp.checkpoint(layer, x, use_reentrant=False)
        return x

    def forward(self, features: list[torch.Tensor]):
        x_res_0, x_res_1, x_res_2, x = features
        if self.do_ds:
            x_ds_3 = self.out_3(x)
        x = self._run_seq(self.dec_block_2, x_res_2 + self.up_2(x), ckpt=False)
        if self.do_ds:
            x_ds_2 = self.out_2(x)
        x = self._run_seq(self.dec_block_1, x_res_1 + self.up_1(x), ckpt=False)
        if self.do_ds:
            x_ds_1 = self.out_1(x)
        x = self._run_seq(self.dec_block_0, x_res_0 + self.up_0(x), ckpt=self.outside_block_checkpointing)
        if self.num_classes is None:
            return x
        x = self.out_0(x)
        if self.do_ds:
            return [x, x_ds_1, x_ds_2, x_ds_3]
        return x
