"""Run a sweep described in YAML.

    base_config: [configs/x.yaml]        experiment: folder name
    baseline: {overrides}                trained first
    pca: {max_components: 512}
    points: {name: {z1: ..., z2: ..., z3: ...}}
    methods: [pca_posthoc, pca_fixed, pca_fixed_trunk, linear, mlp]
    priors: [gaussian, gmm]

Steps already finished are skipped, a failed run does not stop the others, and
``sweep_status.csv`` always shows where things stand.
"""
from __future__ import annotations

import csv
import traceback
from pathlib import Path

import yaml

from ..config import apply_overrides, load_config
from ..data.prepare import prepare
from ..evaluation.evaluate import evaluate
from ..evaluation.report import make_report
from ..interpretation.pca import run_pca
from .trainer import run_dir, train

METHODS = ("pca_posthoc", "pca_fixed", "pca_fixed_trunk", "linear", "mlp")
_METHOD_OVERRIDES = {
    "pca_fixed": {"model.bottleneck": "pca", "model.pca_frozen": True, "model.train_trunk": False},
    "pca_fixed_trunk": {"model.bottleneck": "pca", "model.pca_frozen": True, "model.train_trunk": True},
    "linear": {"model.bottleneck": "linear"},
    "mlp": {"model.bottleneck": "mlp"},
}


def load_sweep(path) -> dict:
    sweep = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    unknown = set(sweep) - {"base_config", "experiment", "overrides", "baseline", "pca", "points", "methods",
                            "priors"}
    if unknown:
        raise KeyError(f"Unknown sweep keys: {sorted(unknown)}")
    bad = set(sweep["methods"]) - set(METHODS)
    if bad:
        raise ValueError(f"Unknown methods: {sorted(bad)}")
    return sweep


def _train_and_evaluate(cfg):
    folder = run_dir(cfg)
    if not (folder / "train_summary.json").exists():
        train(cfg)
    # Sweeps decide on validation. The test split is evaluated once, by hand, at the end.
    if not (folder / "eval_val" / "metrics.json").exists():
        evaluate(folder / "best.pt", split="val", device=cfg["training"]["device"])


def run_sweep(path, overrides: dict | None = None) -> list:
    sweep = load_sweep(path)
    base = load_config(sweep["base_config"], {**sweep.get("overrides", {}), **(overrides or {})})
    root = Path(base["experiment"]["dir"]) / sweep["experiment"]
    base = apply_overrides(base, {"experiment.dir": str(root)})
    root.mkdir(parents=True, exist_ok=True)
    status: list = []

    def step(name, action):
        status.append({"run": name, "state": "running", "error": ""})
        _write_status(root, status)
        print(f"=== {name}", flush=True)
        try:
            action()
            status[-1]["state"] = "done"
        except Exception as error:  # keep the night's sweep going
            traceback.print_exc()
            status[-1].update(state="failed", error=f"{type(error).__name__}: {error}")
        _write_status(root, status)
        return status[-1]["state"] == "done"

    if not (Path(base["data"]["cache"]) / "info.json").exists():
        if not step("prepare", lambda: prepare(base)):
            return status
    baseline = apply_overrides(base, {**sweep.get("baseline", {}), "experiment.name": "baseline",
                                      "model.type": "hveegnet"})
    if not step("baseline", lambda: _train_and_evaluate(baseline)):
        return status
    best = run_dir(baseline) / "best.pt"
    pca_dir = root / "pca"
    pca_file = pca_dir / "pca.pt"
    options = sweep.get("pca") or {}
    if not pca_file.exists():
        if not step("pca", lambda: run_pca(best, pca_dir, base["model"]["latents"],
                                           device=base["training"]["device"], **options)):
            return status

    # Order required by the brief: PCA, then learned linear, then MLP.
    for method in sorted(sweep["methods"], key=METHODS.index):
        for point, latents in sweep["points"].items():
            if method == "pca_posthoc":
                out = root / f"pca_posthoc_{point}" / "eval_val"
                if not (out / "metrics.json").exists():
                    step(f"pca_posthoc_{point}", lambda: evaluate(
                        best, split="val", device=base["training"]["device"], out_dir=out, pca_file=pca_file,
                        pca_dims=latents, interpret=False))
                continue
            for prior in sweep.get("priors", ["gaussian"]):
                name = f"{method}_{prior}_{point}"

                def action(method=method, latents=latents, prior=prior, name=name):
                    changes = {**_METHOD_OVERRIDES[method], "experiment.name": name,
                               "model.type": "dhveegnet", "model.prior": prior, "model.init_from": str(best),
                               **{f"model.latents.{z}": spec for z, spec in latents.items()}}
                    if method.startswith("pca"):
                        changes["model.pca_file"] = str(pca_file)
                    _train_and_evaluate(apply_overrides(base, changes))

                step(name, action)
    step("report", lambda: make_report(root, root / "report"))
    return status


def _write_status(root, status):
    with open(root / "sweep_status.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["run", "state", "error"])
        writer.writeheader()
        writer.writerows(status)


def suggest_points(scree: dict, layouts: dict) -> dict:
    """Sweep points around the PCA zone: below, the 80/90/95/99% thresholds, above."""
    feature = {"z1": "h1", "z2": "h2", "z3": "h3"}

    def size(level, key, threshold, scale=1.0):
        summary = level[key]
        k = summary["needed"][threshold] or len(summary["explained"])
        return max(1, min(len(summary["explained"]), int(round(k * scale))))

    points = {}
    for label, threshold, scale in (("below", "0.8", 0.5), ("p80", "0.8", 1), ("p90", "0.9", 1),
                                    ("p95", "0.95", 1), ("p99", "0.99", 1), ("above", "0.99", 1.5)):
        point = {}
        for z, layout in layouts.items():
            level = scree[feature[z]]
            if layout == "flat":
                point[z] = {"layout": "flat", "dim": size(level, "all", threshold, scale)}
            else:
                point[z] = {"layout": "matrix", "rows": size(level, "rows", threshold, scale),
                            "cols": size(level, "cols", threshold, scale)}
        points[label] = point
    return points
