"""Feature <-> compact latent maps: PCA / learned linear / small MLP, flat or matrix.

flat:   the feature (B, M, H, T) is one vector of M*H*T values -> (B, dim).
matrix: the feature is a matrix (B, R=M*H, T); rows and time are compressed one
        after the other -> (B, rows, cols). This keeps h2 and h3 tractable.

A compressor is affine: code = f(x - mean); the expander returns g(code) + mean.
PCA and linear use the same modules, so PCA weights can simply be copied in.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _mlp(n_in: int, n_out: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ELU(), nn.Linear(hidden, n_out))


def _axis(n_in: int, n_out: int, kind: str, hidden: int) -> nn.Module:
    if kind == "mlp":
        return _mlp(n_in, n_out, hidden)
    return nn.Linear(n_in, n_out, bias=False)


def latent_size(spec: dict) -> int:
    return spec["dim"] if spec["layout"] == "flat" else spec["rows"] * spec["cols"]


def check_spec(name: str, spec: dict, shape: tuple) -> None:
    rows, cols = shape[0] * shape[1], shape[2]
    if spec["layout"] == "flat":
        if not 1 <= spec["dim"] <= rows * cols:
            raise ValueError(f"{name}: dim={spec['dim']} outside 1..{rows * cols}")
    elif not (1 <= spec["rows"] <= rows and 1 <= spec["cols"] <= cols):
        raise ValueError(f"{name}: core {spec['rows']}x{spec['cols']} does not fit a {rows}x{cols} feature")


class Compressor(nn.Module):
    """(B, M, H, T) -> (B, latent_size)."""

    def __init__(self, shape: tuple, spec: dict, kind: str, hidden: int):
        super().__init__()
        self.layout = spec["layout"]
        self.rows, self.cols = shape[0] * shape[1], shape[2]
        kind = "linear" if kind == "pca" else kind
        if self.layout == "flat":
            self.flat = _axis(self.rows * self.cols, spec["dim"], kind, hidden)
            self.register_buffer("mean", torch.zeros(self.rows * self.cols))
        else:
            self.row_map = _axis(self.rows, spec["rows"], kind, hidden)
            self.col_map = _axis(self.cols, spec["cols"], kind, hidden)
            self.register_buffer("mean", torch.zeros(self.rows))

    def forward(self, h):
        if self.layout == "flat":
            return self.flat(h.flatten(1) - self.mean)
        x = h.reshape(h.shape[0], self.rows, self.cols) - self.mean[:, None]
        x = self.row_map(x.transpose(1, 2)).transpose(1, 2)   # (B, rows, T)
        return self.col_map(x).flatten(1)                      # (B, rows*cols)


class Expander(nn.Module):
    """(B, latent_size) -> (B, M, H, T)."""

    def __init__(self, shape: tuple, spec: dict, kind: str, hidden: int):
        super().__init__()
        self.shape, self.layout = tuple(shape), spec["layout"]
        self.rows, self.cols = shape[0] * shape[1], shape[2]
        kind = "linear" if kind == "pca" else kind
        if self.layout == "flat":
            self.flat = _axis(spec["dim"], self.rows * self.cols, kind, hidden)
            self.mean = nn.Parameter(torch.zeros(self.rows * self.cols))
        else:
            self.core = (spec["rows"], spec["cols"])
            self.col_map = _axis(spec["cols"], self.cols, kind, hidden)
            self.row_map = _axis(spec["rows"], self.rows, kind, hidden)
            self.mean = nn.Parameter(torch.zeros(self.rows))

    def forward(self, z):
        if self.layout == "flat":
            x = self.flat(z) + self.mean
        else:
            x = self.col_map(z.reshape(z.shape[0], *self.core))            # (B, rows, T)
            x = self.row_map(x.transpose(1, 2)).transpose(1, 2) + self.mean[:, None]
        return x.reshape(z.shape[0], *self.shape)


@torch.no_grad()
def load_pca(compressor: Compressor, expander: Expander, pca: dict, frozen: bool) -> None:
    """Copy PCA directions (rows of the basis = components) into encoder and decoder."""
    if compressor.layout != pca["layout"]:
        raise ValueError(f"PCA file has layout {pca['layout']}, model uses {compressor.layout}")

    def put(enc: nn.Linear, dec: nn.Linear, basis: torch.Tensor):
        k = enc.out_features
        if basis.shape[0] < k:
            raise ValueError(f"PCA file holds {basis.shape[0]} components, {k} requested")
        enc.weight.copy_(basis[:k])
        dec.weight.copy_(basis[:k].T)

    if compressor.layout == "flat":
        put(compressor.flat, expander.flat, pca["basis"])
    else:
        put(compressor.row_map, expander.row_map, pca["row_basis"])
        put(compressor.col_map, expander.col_map, pca["col_basis"])
    compressor.mean.copy_(pca["mean"])
    expander.mean.copy_(pca["mean"])
    if frozen:
        for p in list(compressor.parameters()) + list(expander.parameters()):
            p.requires_grad_(False)


def n_coefficients(shape: tuple, spec: dict) -> float:
    """Compression ratio helper: original values / latent values."""
    return math.prod(shape) / latent_size(spec)
