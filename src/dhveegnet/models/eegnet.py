"""EEGNet blocks exactly as in the hvEEGNet authors' code (branch hvEEGNet_paper).

Every size that depends on channels or time is derived from the arguments.
Feature names used by this project:
    h3 = TE(x)   (B, F1, C, T)       temporal filters, space still separate
    h2 = SP(h3)  (B, F1*D, 1, T)     after the spatial filter
    h1 = SC(h2)  (B, F1*D, 1, T//p)  after the separable convolution (deepest)
"""
from __future__ import annotations

import torch
from torch import nn


def feature_shapes(m: dict, n_channels: int, n_samples: int) -> dict:
    f1, f2, pool = m["temporal_filters"], m["temporal_filters"] * m["depth_multiplier"], m["pool_separable"]
    if n_samples % pool:
        raise ValueError(f"The segment length ({n_samples}) must be a multiple of pool_separable ({pool})")
    return {"h1": (f2, 1, n_samples // pool), "h2": (f2, 1, n_samples), "h3": (f1, n_channels, n_samples)}


class Encoder(nn.Module):
    def __init__(self, m: dict, n_channels: int):
        super().__init__()
        f1, f2 = m["temporal_filters"], m["temporal_filters"] * m["depth_multiplier"]
        self.te = nn.Sequential(
            nn.Conv2d(1, f1, (1, m["kernel_temporal"]), padding="same", bias=False),
            nn.BatchNorm2d(f1),
        )
        self.sp = nn.Sequential(
            nn.Conv2d(f1, f2, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.Dropout2d(m["dropout"]),
        )
        self.sc = nn.Sequential(
            nn.Conv2d(f2, f2, (1, m["kernel_separable"]), groups=f2, padding="same", bias=False),
            nn.Conv2d(f2, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, m["pool_separable"])),
            nn.Dropout2d(m["dropout"]),
        )

    def forward(self, x):
        h3 = self.te(x)
        h2 = self.sp(h3)
        h1 = self.sc(h2)
        return h1, h2, h3


class Decoder(nn.Module):
    """Upsampling decoder. The three blocks are applied separately by the hierarchy."""

    def __init__(self, m: dict, n_channels: int):
        super().__init__()
        f1, f2 = m["temporal_filters"], m["temporal_filters"] * m["depth_multiplier"]
        self.dec_sc = nn.Sequential(
            nn.Dropout2d(m["dropout"]),
            nn.Upsample(scale_factor=(1, m["pool_separable"])),
            nn.ELU(),
            nn.BatchNorm2d(f2),
            nn.Conv2d(f2, f2, 1, bias=False),
            nn.Conv2d(f2, f2, (1, m["kernel_separable"]), groups=f2, padding="same", bias=False),
        )
        self.dec_sp = nn.Sequential(
            nn.Dropout2d(m["dropout"]),
            nn.ELU(),
            nn.BatchNorm2d(f2),
            nn.ConvTranspose2d(f2, f1, (n_channels, 1), groups=f1, bias=False),
        )
        self.dec_te = nn.Sequential(
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, 1, (1, m["kernel_temporal"]), padding="same", bias=False),
        )


class Combine(nn.Module):
    """Phi: 1x1 convolution over the concatenation of two tensors (learned weighted sum)."""

    def __init__(self, depth_a: int, depth_b: int, depth_out: int):
        super().__init__()
        self.mix = nn.Conv2d(depth_a + depth_b, depth_out, 1)

    def forward(self, a, b):
        return self.mix(torch.cat([a, b], dim=1))
