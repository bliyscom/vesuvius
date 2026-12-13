"""Parameter-matched 3D Vesuvius Ink Detection Baselines (ResUNet3D, MedNeXt3D, ResNet3D_FPN)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CubicResBlock3D(nn.Module):
    def __init__(self, c: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, c)
        self.conv1 = nn.Conv3d(c, c, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, c)
        self.conv2 = nn.Conv3d(c, c, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class ResUNet3D(nn.Module):
    """3-scale Simple-Cubic 3D Residual U-Net (~1.02M params)."""

    def __init__(self, in_ch: int = 1, out_ch: int = 16, c1: int = 24, c2: int = 48, c3: int = 96, n_mid: int = 1):
        super().__init__()
        self.stem = nn.Conv3d(in_ch, c1, kernel_size=3, padding=1)
        self.enc1 = CubicResBlock3D(c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = CubicResBlock3D(c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.mids = nn.ModuleList([CubicResBlock3D(c3) for _ in range(n_mid)])
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = CubicResBlock3D(c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = CubicResBlock3D(c1)
        self.head = nn.Sequential(nn.GroupNorm(8, c1), nn.GELU(), nn.Conv3d(c1, out_ch, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(self.stem(x))
        h2 = self.enc2(self.down1(h1))
        h3 = self.down2(h2)
        for blk in self.mids:
            h3 = blk(h3)
        u2 = self.dec2(self.up2(h3) + h2)
        u1 = self.dec1(self.up1(u2) + h1)
        return self.head(u1)


class MedNeXtBlock3D(nn.Module):
    def __init__(self, c: int, exp_r: int = 4, kernel_size: int = 3, groups: int = 8):
        super().__init__()
        self.dw = nn.Conv3d(c, c, kernel_size=kernel_size, padding=kernel_size // 2, groups=c)
        self.norm = nn.GroupNorm(groups, c)
        self.pw1 = nn.Conv3d(c, c * exp_r, kernel_size=1)
        self.pw2 = nn.Conv3d(c * exp_r, c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class MedNeXt3D(nn.Module):
    """Parameter-matched 3-scale MedNeXt-3D (~1.03M params, official ScrollPrize/villa reference)."""

    def __init__(self, in_ch: int = 1, out_ch: int = 16, c1: int = 32, c2: int = 64, c3: int = 128):
        super().__init__()
        self.stem = nn.Conv3d(in_ch, c1, kernel_size=3, padding=1)
        self.enc1 = nn.Sequential(MedNeXtBlock3D(c1, 4), MedNeXtBlock3D(c1, 4))
        self.down1 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(MedNeXtBlock3D(c2, 4), MedNeXtBlock3D(c2, 4))
        self.down2 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.mid = nn.Sequential(*[MedNeXtBlock3D(c3, 4) for _ in range(5)])
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(MedNeXtBlock3D(c2, 4), MedNeXtBlock3D(c2, 4))
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(MedNeXtBlock3D(c1, 4), MedNeXtBlock3D(c1, 4))
        self.head = nn.Sequential(nn.GroupNorm(8, c1), nn.GELU(), nn.Conv3d(c1, out_ch, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(self.stem(x))
        h2 = self.enc2(self.down1(h1))
        h3 = self.mid(self.down2(h2))
        u2 = self.dec2(self.up2(h3) + h2)
        u1 = self.dec1(self.up1(u2) + h1)
        return self.head(u1)


class Bottleneck3D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, mid_ratio: float = 0.25):
        super().__init__()
        c_mid = max(16, int(c_out * mid_ratio))
        self.conv1 = nn.Conv3d(c_in, c_mid, kernel_size=1, bias=False)
        self.bn1 = nn.GroupNorm(min(8, c_mid), c_mid)
        self.conv2 = nn.Conv3d(c_mid, c_mid, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(min(8, c_mid), c_mid)
        self.conv3 = nn.Conv3d(c_mid, c_out, kernel_size=1, bias=False)
        self.bn3 = nn.GroupNorm(min(8, c_out), c_out)
        self.shortcut = (
            nn.Sequential(nn.Conv3d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(min(8, c_out), c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = F.gelu(self.bn2(self.conv2(h)))
        return F.gelu(self.bn3(self.conv3(h)) + self.shortcut(x))


class ResNet3D_FPN(nn.Module):
    """Canonical Vesuvius 4-stage ResNet-3D + FPN decoder (~1.20M params)."""

    def __init__(self, in_ch: int = 1, out_ch: int = 16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_ch, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        self.layer1 = nn.Sequential(Bottleneck3D(32, 64), Bottleneck3D(64, 64))
        self.layer2 = nn.Sequential(Bottleneck3D(64, 128, stride=2), Bottleneck3D(128, 128), Bottleneck3D(128, 128))
        self.layer3 = nn.Sequential(Bottleneck3D(128, 192, stride=2), Bottleneck3D(192, 192), Bottleneck3D(192, 192), Bottleneck3D(192, 192))
        self.layer4 = nn.Sequential(Bottleneck3D(192, 256, stride=2), Bottleneck3D(256, 256), Bottleneck3D(256, 256))
        self.lat4, self.lat3, self.lat2, self.lat1 = nn.Conv3d(256, 64, 1), nn.Conv3d(192, 64, 1), nn.Conv3d(128, 64, 1), nn.Conv3d(64, 32, 1)
        self.smooth3 = nn.Sequential(nn.Conv3d(64, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU())
        self.smooth2 = nn.Sequential(nn.Conv3d(64, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        self.head = nn.Sequential(nn.Conv3d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU(), nn.Conv3d(32, out_ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(self.lat4(c4), size=c3.shape[2:], mode="trilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="trilinear", align_corners=False))
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:], mode="trilinear", align_corners=False)
        return self.head(p1)
