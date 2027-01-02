"""PCA of the trained features h1, h2, h3 on the training split, streaming over batches.

matrix layout: two PCAs, one over the rows (R x R covariance) and one over time
(T x T covariance), both exact. flat layout: exact covariance up to 4096 values,
otherwise randomised subspace iteration limited to ``max_components``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.dataset import Segments, loader
from ..models.build import load_checkpoint
from ..models.dhveegnet import FEATURE_OF
from ..utils import resolve_device, write_json

THRESHOLDS = (0.80, 0.90, 0.95, 0.99)
EXACT_LIMIT = 4096


def _eig(cov: torch.Tensor):
    values, vectors = torch.linalg.eigh(cov)
    order = torch.argsort(values, descending=True)
    return values[order].clamp_min(0), vectors[:, order].T      # components as rows


def _summary(values: torch.Tensor, total: float) -> dict:
    ratio = (values / max(total, 1e-30)).cpu().numpy()
    cumulative = np.cumsum(ratio)
    needed = {}
    for th in THRESHOLDS:
        idx = int(np.searchsorted(cumulative, th - 1e-9))
        needed[str(th)] = idx + 1 if idx < len(cumulative) else None   # None: beyond max_components
    # Elbow: point farthest from the straight line joining the ends of the cumulative curve.
    line = np.linspace(cumulative[0], cumulative[-1], len(cumulative))
    return {"explained": ratio.tolist(), "cumulative": cumulative.tolist(), "needed": needed,
            "elbow": int(np.argmax(cumulative - line)) + 1}


class _Features:
    def __init__(self, model, data, device):
        self.model, self.data, self.device = model, data, device

    @torch.no_grad()
    def __iter__(self):
        for x in self.data:
            h1, h2, h3 = self.model.encoder(x.to(self.device))
            yield {"h1": h1, "h2": h2, "h3": h3}


def _matrix(h):
    return h.reshape(h.shape[0], h.shape[1] * h.shape[2], h.shape[3]).double()


@torch.no_grad()
def fit_pca(features, specs: dict, max_components: int = 512, seed: int = 0) -> dict:
    """``features`` is a re-iterable of {name: tensor}; ``specs`` is {name: layout}."""
    generator = torch.Generator().manual_seed(seed)
    mean_sum, count = {}, {}
    for batch in features:
        for name, layout in specs.items():
            x = _matrix(batch[name])
            part = x.sum(dim=(0, 2)) if layout == "matrix" else x.flatten(1).sum(0)
            mean_sum[name] = mean_sum.get(name, 0) + part
            count[name] = count.get(name, 0) + x.shape[0] * (x.shape[2] if layout == "matrix" else 1)
    mean = {n: mean_sum[n] / count[n] for n in specs}

    def centred(name, h):
        x = _matrix(h)
        return x - mean[name][:, None] if specs[name] == "matrix" else x.flatten(1) - mean[name]

    covs, total, big = {}, {}, {}
    for batch in features:
        for name, layout in specs.items():
            x = centred(name, batch[name])
            total[name] = total.get(name, 0.0) + float((x ** 2).sum())
            if layout == "matrix":
                rows = torch.einsum("brt,bst->rs", x, x)
                cols = torch.einsum("brt,bru->tu", x, x)
                prev = covs.get(name, (0, 0))
                covs[name] = (prev[0] + rows, prev[1] + cols)
            elif x.shape[1] <= EXACT_LIMIT:
                covs[name] = covs.get(name, 0) + x.T @ x
            else:
                big[name] = x.shape[1]

    # Randomised PCA for very long flat vectors.
    ranges = {n: torch.randn(d, min(max_components + 16, d), generator=generator, dtype=torch.float64)
              for n, d in big.items()}
    for _ in range(3 if big else 0):
        acc = {n: 0 for n in big}
        for batch in features:
            for name in big:
                x = centred(name, batch[name])
                q = ranges[name].to(x.device)
                acc[name] = acc[name] + x.T @ (x @ q)
        previous = ranges
        ranges = {n: torch.linalg.qr(acc[n])[0].cpu() for n in big}
    if big:
        # Rayleigh-Ritz inside the final subspace.
        small = {n: 0 for n in big}
        for batch in features:
            for name in big:
                x = centred(name, batch[name])
                p = x @ ranges[name].to(x.device)
                small[name] = small[name] + p.T @ p
        del previous

    levels = {}
    for name, layout in specs.items():
        if layout == "matrix":
            row_values, row_basis = _eig(covs[name][0])
            col_values, col_basis = _eig(covs[name][1])
            levels[name] = {"layout": layout, "mean": mean[name].float().cpu(),
                            "row_basis": row_basis[:max_components].float().cpu(),
                            "col_basis": col_basis[:max_components].float().cpu(),
                            "rows": _summary(row_values[:max_components], total[name]),
                            "cols": _summary(col_values[:max_components], total[name])}
        else:
            if name in big:
                values, rotation = _eig(small[name])
                basis = rotation @ ranges[name].to(rotation.device).T
            else:
                values, basis = _eig(covs[name])
            levels[name] = {"layout": layout, "mean": mean[name].float().cpu(),
                            "basis": basis[:max_components].float().cpu(),
                            "all": _summary(values[:max_components], total[name])}
    return levels


def run_pca(checkpoint, out_dir, cfg_latents: dict, cache=None, device="cuda", batch_size=30,
            max_components=512, max_segments=None) -> dict:
    """Fit on the training split of a baseline checkpoint; writes pca.pt and scree.json."""
    device = resolve_device(device)
    model, ckpt = load_checkpoint(checkpoint, device)
    if ckpt["config"]["model"]["type"] != "hveegnet":
        raise ValueError("PCA is fitted on the features of a trained hveegnet baseline")
    data = Segments(cache or ckpt["config"]["data"]["cache"], "train", max_segments,
                    ckpt["config"]["data"]["classes"])
    specs = {FEATURE_OF[z]: spec["layout"] for z, spec in cfg_latents.items()}
    levels = fit_pca(_Features(model, loader(data, batch_size), device), specs, max_components)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"levels": levels, "baseline": str(checkpoint), "n_segments": len(data)}, out / "pca.pt")
    scree = {name: {k: v for k, v in level.items() if k in ("layout", "rows", "cols", "all")}
             for name, level in levels.items()}
    write_json(out / "scree.json", scree)
    return scree
