"""Evaluate a checkpoint on a split: reconstruction metrics, latent diagnostics, interpretation.

Output folder (inside the run): metrics.json, per_channel.csv, per_segment.csv,
latents.npz, examples.npz. Reconstructions are deterministic (posterior means).
Post-hoc PCA: same code with a feature hook that truncates h1, h2, h3.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.dataset import Segments, loader
from ..losses.vae import gaussian_kl, kl_terms, reconstruction_terms
from ..metrics import latent as latent_metrics
from ..metrics.reconstruction import all_metrics, band_power
from ..models.build import count_parameters, load_checkpoint
from ..models.compress import latent_size
from ..models.dhveegnet import FEATURE_OF
from ..utils import resolve_device, write_json

LABELS = ("condition", "age_group", "sex", "class")


def pca_hook(pca_levels: dict, dims: dict, device):
    """Replace each feature with its reconstruction from the first components."""
    def hook(name, h):
        level, spec = pca_levels[name], dims[name]
        shape = h.shape
        mean = level["mean"].to(device)
        if level["layout"] == "flat":
            basis = level["basis"][:spec["dim"]].to(device)
            x = h.flatten(1) - mean
            return ((x @ basis.T) @ basis + mean).reshape(shape)
        u = level["row_basis"][:spec["rows"]].to(device)
        v = level["col_basis"][:spec["cols"]].to(device)
        x = h.reshape(shape[0], -1, shape[-1]) - mean[:, None]
        core = u @ x @ v.T
        return (u.T @ core @ v + mean[:, None]).reshape(shape)
    return hook


@torch.no_grad()
def _collect(model, data, device, cfg, feature_hook=None, keep_signals=True):
    """Run a split. Returns latent means, KL per dim and, if ``keep_signals``, signals in uV.

    Without signals only per-segment spectral variables are kept: a whole training
    split would not fit in memory.
    """
    model.eval()
    gmm = getattr(model, "gmm", None)
    originals, recons, mus, resp, kl_sum, sdtw = [], [], {}, [], {}, []
    n = 0
    for x in loader(data, cfg["evaluation"]["batch_size"]):
        x = x.to(device)
        out = model(x, sample=False, feature_hook=feature_hook)
        if keep_signals:
            # soft-DTW is reported for every run, whatever it was trained with.
            sdtw.append(reconstruction_terms(x, out.x_hat, {**cfg["loss"], "dtw_weight": 1.0, "mse_weight": 0.0,
                                                            "dtw_chunk": cfg["evaluation"]["dtw_chunk"]})["dtw"].cpu())
        if keep_signals:
            originals.append(data.to_microvolts(x[:, 0].cpu().numpy()))
            recons.append(data.to_microvolts(out.x_hat[:, 0].cpu().numpy()))
        for name, lat in out.latents.items():
            mu = lat.mu.flatten(1)
            # The baseline maps are huge: keep z1 in full and the others only as statistics.
            if name == "z1":
                mus.setdefault(name, []).append(mu.cpu().numpy())
            else:
                stats = mus.setdefault(name, {"s": 0, "q": 0})
                stats["s"] = stats["s"] + mu.double().sum(0).cpu()
                stats["q"] = stats["q"] + (mu.double() ** 2).sum(0).cpu()
            kl = gaussian_kl(lat.mu, lat.logvar, lat.mu_p, lat.logvar_p).flatten(1)
            kl_sum[name] = kl_sum.get(name, 0) + kl.sum(0).double().cpu()
        if gmm is not None:
            resp.append(gmm.responsibilities(out.latents["z1"].mu).cpu().numpy())
        n += len(x)
    result = {"x": np.concatenate(originals) if keep_signals else None,
              "x_hat": np.concatenate(recons) if keep_signals else None,
              "soft_dtw": torch.cat(sdtw).numpy() if sdtw else None,
              "z1": np.concatenate(mus["z1"]),
              "kl_per_dim": {k: (v / n).numpy() for k, v in kl_sum.items()},
              "resp": np.concatenate(resp) if resp else None}
    result["mu_variance"] = {"z1": result["z1"].var(0)}
    for name in ("z2", "z3"):
        s, q = mus[name]["s"] / n, mus[name]["q"] / n
        result["mu_variance"][name] = (q - s ** 2).clamp_min(0).numpy()
    return result


def _units(result) -> dict:
    out = {}
    for name, kl in result["kl_per_dim"].items():
        variance = result["mu_variance"][name]
        active = int((variance > latent_metrics.ACTIVE_THRESHOLD).sum())
        out[name] = {"dimensions": int(kl.size), "active_units": active,
                     "kl_units": int((kl > latent_metrics.ACTIVE_THRESHOLD).sum()),
                     "kl_total": float(kl.sum()), "posterior_collapse": active == 0}
    return out


def _sizes(ckpt) -> dict:
    m = ckpt["config"]["model"]
    from ..models.eegnet import feature_shapes

    shapes = feature_shapes(m, ckpt["n_channels"], ckpt["n_samples"])
    original = {z: int(np.prod(shapes[FEATURE_OF[z]])) for z in FEATURE_OF}
    compact = original if m["type"] == "hveegnet" else {z: latent_size(m["latents"][z]) for z in FEATURE_OF}
    return {"original": {**original, "total": sum(original.values())},
            "model": {**compact, "total": sum(compact.values())},
            "compression_ratio": sum(original.values()) / sum(compact.values()),
            "input_values": ckpt["n_channels"] * ckpt["n_samples"]}


def evaluate(checkpoint, split="test", device="cuda", cache=None, out_dir=None, pca_file=None,
             pca_dims: dict | None = None, interpret: bool = True) -> dict:
    device = resolve_device(device)
    model, ckpt = load_checkpoint(checkpoint, device)
    cfg = ckpt["config"]
    cache = cache or cfg["data"]["cache"]
    max_segments = cfg["evaluation"]["max_segments"]
    data = Segments(cache, split, max_segments, cfg["data"]["classes"])
    if data.info["channels"] != ckpt["channels"]:
        raise ValueError("The cache and the checkpoint use different channels")
    hook = None
    if pca_file:
        levels = torch.load(pca_file, map_location="cpu", weights_only=False)["levels"]
        hook = pca_hook(levels, {FEATURE_OF[z]: s for z, s in pca_dims.items()}, device)

    result = _collect(model, data, device, cfg, hook)
    x, y = result["x"], result["x_hat"]
    sfreq = data.info["sfreq"]
    # Metrics in batches: correlation and PLV matrices are N x C x C.
    step = cfg["evaluation"]["batch_size"]
    parts = [all_metrics(x[i:i + step], y[i:i + step], sfreq, device, cfg["evaluation"]["dtw_chunk"])
             for i in range(0, len(x), step)]
    values = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    values["mse"] = ((x - y) ** 2).mean(-1)          # microvolts squared

    out = Path(out_dir) if out_dir else Path(checkpoint).parent / f"eval_{split}"
    out.mkdir(parents=True, exist_ok=True)
    per_channel = pd.DataFrame({"channel": data.info["channels"],
                                **{k: v.mean(0) for k, v in values.items() if v.ndim == 2}})
    per_channel.to_csv(out / "per_channel.csv", index=False)
    segments = data.table.copy()
    for k, v in values.items():
        segments[k] = v.mean(1) if v.ndim == 2 else v
    segments.to_csv(out / "per_segment.csv", index=False)

    sizes = _sizes(ckpt)
    if pca_file:
        compact = {z: latent_size(s) for z, s in pca_dims.items()}
        sizes["model"] = {**compact, "total": sum(compact.values())}
        sizes["compression_ratio"] = sizes["original"]["total"] / sizes["model"]["total"]
    summary = {"checkpoint": str(checkpoint), "split": split, "n_segments": len(data),
               "method": "pca_posthoc" if pca_file else
               ("hveegnet" if cfg["model"]["type"] == "hveegnet" else cfg["model"]["bottleneck"]),
               "prior": cfg["model"]["prior"], "sizes": sizes, "parameters": count_parameters(model),
               "reconstruction": {k: float(np.mean(v)) for k, v in values.items()}}
    if result["soft_dtw"] is not None:
        summary["reconstruction"]["soft_dtw"] = float(result["soft_dtw"].mean())
    if not pca_file:
        summary["latents"] = _units(result)

    # Best and worst segments for the plots.
    order = np.argsort(values["dtw"].mean(1))
    pick = np.unique(np.concatenate([order[:3], order[-3:]]))
    pick = pick[np.argsort(values["dtw"].mean(1)[pick])]
    np.savez_compressed(out / "examples.npz", x=x[pick], x_hat=y[pick], sfreq=sfreq,
                        channels=np.array(data.info["channels"]),
                        labels=np.array([f"{data.table.subject.iat[i]} {data.table['class'].iat[i]} "
                                         f"{data.table.condition.iat[i]}" for i in pick]),
                        dtw=values["dtw"].mean(1)[pick])

    if interpret and not pca_file:
        summary["interpretation"] = _interpret(model, result, data, cache, device, cfg, out)
    write_json(out / "metrics.json", summary)
    return summary


def _interpret(model, result, data, cache, device, cfg, out) -> dict:
    z = result["z1"]
    labels = {k: data.table[k].astype(str).to_numpy() for k in LABELS if k in data.table and
              data.table[k].notna().any()}
    variables = {f"power_{k}": np.log(v.mean(1) + 1e-12) for k, v in
                 band_power(result["x"], data.info["sfreq"]).items()}
    variables["amplitude"] = result["x"].std(-1).mean(1)
    variables["peak_amplitude"] = np.abs(result["x"]).max((1, 2))
    if "age" in data.table:
        variables["age"] = pd.to_numeric(data.table["age"], errors="coerce").to_numpy(float)
    for name, values in labels.items():
        uniques = sorted(set(values) - {"nan"})
        if len(uniques) == 2:
            variables[f"{name}={uniques[1]}"] = (values == uniques[1]).astype(float)
    report = {"correlations": latent_metrics.correlations(z, variables), "probes": {}}

    train = Segments(cache, "train", cfg["evaluation"]["max_segments"], cfg["data"]["classes"])
    train_result = _collect(model, train, device, cfg, keep_signals=False)
    for name, values in labels.items():
        probe = latent_metrics.linear_probe(train_result["z1"], train.table[name].astype(str).to_numpy(),
                                            z, values)
        if probe:
            report["probes"][name] = probe
    arrays = {"z1": z, "segment": data.table["segment"].to_numpy()}
    arrays.update({f"label_{k}": v.astype(str) for k, v in labels.items()})
    if result["resp"] is not None:
        report["mixture"] = latent_metrics.mixture_report(result["resp"], labels)
        arrays["component"] = result["resp"].argmax(1)
    np.savez_compressed(out / "latents.npz", **arrays)
    return report
