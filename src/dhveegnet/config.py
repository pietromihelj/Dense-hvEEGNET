"""Configuration: one default tree, overridden by YAML files and ``--set a.b=value``.

Unknown keys are rejected so that a typo cannot silently change an experiment.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "experiment": {"name": "run", "dir": "experiments", "seed": 0},
    "data": {
        "dataset": "synthetic",          # synthetic | lemon | tuab
        "root": None,                    # folder with the raw files (never copied into the repo)
        "metadata": None,                # LEMON META csv
        "cache": "cache/synthetic",      # prepared segments
        "sfreq": 250.0,
        "segment_seconds": 4.0,
        "channels": None,                # list of names; None = dataset default
        "missing_channels": "drop_recording",  # drop_recording | interpolate | zero_with_mask | common_subset
        "conditions": None,              # e.g. [EC] ; None = all
        "age_groups": None,              # e.g. [young]
        "classes": None,                 # e.g. [normal]: applied when reading the cache
        "max_recordings": None,
        "bandpass": [0.5, 100.0],
        "notch": 50.0,                   # Hz, null to disable
        "scaling": "none",               # none | global | channel  (statistics from train only)
        "split": [0.70, 0.15, 0.15],
        "split_seed": 0,
        "qc": {"max_abs_uv": 500.0, "flat_std_uv": 0.1, "max_saturated_fraction": 0.05},
        "synthetic": {"n_subjects": 24, "n_channels": 19, "seconds": 16.0},
    },
    "model": {
        "type": "hveegnet",              # hveegnet (paper) | dhveegnet (compact)
        "temporal_filters": 8,
        "depth_multiplier": 2,
        "kernel_temporal": 128,
        "kernel_separable": 32,
        "pool_separable": 10,
        "dropout": 0.5,
        # compact model only
        "bottleneck": "linear",          # pca | linear | mlp
        "mlp_hidden": 128,
        "latents": {
            "z1": {"layout": "flat", "dim": 64},
            "z2": {"layout": "matrix", "rows": 8, "cols": 16},
            "z3": {"layout": "matrix", "rows": 16, "cols": 32},
        },
        "prior": "gaussian",             # gaussian | gmm  (gmm acts on z1)
        "gmm_components": 4,
        "init_from": None,               # checkpoint of a trained hveegnet (trunk + decoder blocks)
        "pca_file": None,                # output of `dhveegnet pca`
        "pca_frozen": True,
        "train_trunk": True,
    },
    # reconstruction = dtw_weight * soft-DTW + mse_weight * squared error, both summed over time
    # and channels (so the two terms have the same scale). mse_weight: 0 is the paper's loss.
    "loss": {"dtw_weight": 1.0, "mse_weight": 1.0, "gamma": 1.0, "dtw_chunk": 2048, "beta": 1.0,
             "dtw_backend": "auto"},       # auto (cuda kernels on GPU) | cuda | torch
    "training": {
        "device": "cuda",                # cuda | cpu | auto. 'cuda' fails if no GPU is found.
        "epochs": 80,
        "batch_size": 30,
        "lr": 0.01,
        "weight_decay": 0.01,
        "lr_gamma": 0.999,
        "num_workers": 4,
        "log_every": 10,
        "plot_every": 5,
        "max_train_batches": None,
        "max_val_batches": None,
        "max_val_segments": None,       # validation subset spread over the whole split
    },
    "evaluation": {"batch_size": 30, "max_segments": None, "dtw_chunk": 2048},
}

# Sections whose content replaces the default instead of being merged key by key.
_REPLACE = {"model.latents.z1", "model.latents.z2", "model.latents.z3"}


def _merge(base: dict, new: dict, prefix: str = "") -> dict:
    for key, value in new.items():
        path = f"{prefix}{key}"
        if key not in base:
            raise KeyError(f"Unknown configuration key: {path}")
        if isinstance(base[key], dict) and path not in _REPLACE:
            if not isinstance(value, dict):
                raise TypeError(f"{path} must be a mapping")
            _merge(base[key], value, path + ".")
        else:
            base[key] = copy.deepcopy(value)
    return base


def _dotted(key: str, value) -> dict:
    out = value
    for part in reversed(key.split(".")):
        out = {part: out}
    return out


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """``overrides`` maps dotted keys to values. Returns a new validated config."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        _merge(cfg, _dotted(key, value))
    validate(cfg)
    return cfg


def parse_set(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        out[key] = yaml.safe_load(raw)
    return out


def load_config(paths=(), overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        with open(path, encoding="utf-8") as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    return apply_overrides(cfg, overrides or {})


def validate(cfg: dict) -> None:
    def choice(value, options, name):
        if value not in options:
            raise ValueError(f"{name} must be one of {options}, got {value!r}")

    d, m = cfg["data"], cfg["model"]
    choice(d["dataset"], ("synthetic", "lemon", "tuab"), "data.dataset")
    choice(d["missing_channels"],
           ("drop_recording", "interpolate", "zero_with_mask", "common_subset"), "data.missing_channels")
    choice(d["scaling"], ("none", "global", "channel"), "data.scaling")
    choice(m["type"], ("hveegnet", "dhveegnet"), "model.type")
    choice(m["bottleneck"], ("pca", "linear", "mlp"), "model.bottleneck")
    choice(m["prior"], ("gaussian", "gmm"), "model.prior")
    weights = (cfg["loss"]["dtw_weight"], cfg["loss"]["mse_weight"])
    if min(weights) < 0 or sum(weights) == 0:
        raise ValueError("loss.dtw_weight and loss.mse_weight must be >= 0 and not both zero")
    choice(cfg["loss"]["dtw_backend"], ("auto", "cuda", "torch"), "loss.dtw_backend")
    choice(cfg["training"]["device"], ("cuda", "cpu", "auto"), "training.device")
    if abs(sum(d["split"]) - 1.0) > 1e-6 or len(d["split"]) != 3:
        raise ValueError("data.split must be three fractions summing to 1")
    for name, spec in m["latents"].items():
        choice(spec.get("layout"), ("flat", "matrix"), f"model.latents.{name}.layout")
        needed = {"layout", "dim"} if spec["layout"] == "flat" else {"layout", "rows", "cols"}
        if set(spec) != needed:
            raise ValueError(f"model.latents.{name} needs exactly the keys {sorted(needed)}")
    if m["type"] == "dhveegnet" and m["bottleneck"] == "pca" and not m["pca_file"]:
        raise ValueError("bottleneck=pca needs model.pca_file")


def save_config(cfg: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
