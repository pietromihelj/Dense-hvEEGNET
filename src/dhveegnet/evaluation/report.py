"""Collect every evaluation under an experiment folder into tables, figures and report.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..metrics.latent import mode_stability
from ..metrics.reconstruction import spectrum
from ..utils import read_json

MARGIN = 0.05  # practical criterion: within 1-5% of the baseline error


def results_table(experiments: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(experiments.rglob("metrics.json")):
        m = read_json(path)
        if "reconstruction" not in m:
            continue
        row = {"run": path.parent.parent.name if path.parent.name.startswith("eval") else path.parent.name,
               "method": m["method"], "prior": m["prior"], "split": m["split"],
               **{f"dim_{k}": v for k, v in m["sizes"]["model"].items()},
               "compression_ratio": m["sizes"]["compression_ratio"],
               **{k: m["reconstruction"].get(k) for k in
                  ("dtw", "soft_dtw", "mse", "pcc", "nrmse", "phase_mae", "corr_mae", "plv_mae")}}
        for level, units in m.get("latents", {}).items():
            row[f"active_{level}"] = units["active_units"]
            row[f"kl_{level}"] = units["kl_total"]
        row["folder"] = str(path.parent)
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        for split, group in table.groupby("split"):
            base = group.loc[group.method == "hveegnet", "dtw"]
            if len(base):
                table.loc[group.index, "dtw_vs_baseline"] = group["dtw"] / base.min() - 1
    return table


def _decision_rows(table):
    """Validation rows when there are any: model choices must not be made on test."""
    return table[table.split == "val"] if (table.split == "val").any() else table


def _compression_curve(table, out):
    table = _decision_rows(table)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method, group in table[table.method != "hveegnet"].groupby("method"):
        group = group.sort_values("dim_total")
        ax.plot(group.dim_total, group.dtw, "o-", label=method)
        for _, r in group.iterrows():
            ax.annotate(f"{r.dim_z1}/{r.dim_z2}/{r.dim_z3}", (r.dim_total, r.dtw), fontsize=6)
    base = table[table.method == "hveegnet"]
    if len(base):
        value = base.dtw.min()
        ax.axhline(value, color="black", lw=1, label="hvEEGNet")
        ax.axhline(value * (1 + MARGIN), color="black", lw=0.8, ls="--", label=f"+{MARGIN:.0%}")
    ax.set_xscale("log")
    ax.set_xlabel("total latent dimensions (labels: z1/z2/z3)")
    ax.set_ylabel("normalised DTW")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compression_curve.png", dpi=150)
    plt.close(fig)


def _scree_plots(experiments, out):
    made = []
    for path in sorted(experiments.rglob("scree.json")):
        levels = read_json(path)
        panels = [(name, key, level[key]) for name, level in sorted(levels.items())
                  for key in ("all", "rows", "cols") if key in level]
        fig, axes = plt.subplots(len(panels), 2, figsize=(9, 2.4 * len(panels)), squeeze=False)
        for (name, key, s), (left, right) in zip(panels, axes):
            left.plot(np.arange(1, len(s["explained"]) + 1), s["explained"])
            left.set_yscale("log")
            left.set_title(f"{name} {key}: explained variance")
            right.plot(np.arange(1, len(s["cumulative"]) + 1), s["cumulative"])
            right.axvline(s["elbow"], color="grey", ls="--")
            right.set_title(f"cumulative (elbow {s['elbow']}; 95%: {s['needed']['0.95']})")
        fig.tight_layout()
        target = out / f"scree_{path.parent.name}.png"
        fig.savefig(target, dpi=130)
        plt.close(fig)
        made.append(target.name)
    return made


def _examples(folder: Path, out: Path, run: str):
    data = np.load(folder / "examples.npz")
    x, y, sfreq = data["x"], data["x_hat"], float(data["sfreq"])
    n = len(x)
    fig, axes = plt.subplots(n, 2, figsize=(12, 1.9 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 1]})
    t = np.arange(x.shape[-1]) / sfreq
    for i in range(n):
        channel = int(np.argmax(((x[i] - y[i]) ** 2).mean(-1))) if i == n - 1 else 0
        axes[i, 0].plot(t, x[i, channel], lw=0.8, label="original")
        axes[i, 0].plot(t, y[i, channel], lw=0.8, label="reconstructed")
        axes[i, 0].set_title(f"{data['labels'][i]} | {data['channels'][channel]} | DTW {data['dtw'][i]:.2f}",
                             fontsize=8)
        f, px = spectrum(x[i, channel], sfreq)
        _, py = spectrum(y[i, channel], sfreq)
        axes[i, 1].semilogy(f, px, lw=0.8)
        axes[i, 1].semilogy(f, py, lw=0.8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"examples_{run}.png", dpi=110)
    plt.close(fig)


def _amplitude(folder: Path, out: Path, run: str):
    table = pd.read_csv(folder / "per_channel.csv")
    fig, ax = plt.subplots(figsize=(max(8, 0.2 * len(table)), 3.5))
    index = np.arange(len(table))
    ax.bar(index - 0.2, table.amplitude_original, 0.4, label="original")
    ax.bar(index + 0.2, table.amplitude_reconstructed, 0.4, label="reconstructed")
    ax.set_xticks(index, table.channel, rotation=90, fontsize=7)
    ax.set_ylabel("mean amplitude (uV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"amplitude_{run}.png", dpi=110)
    plt.close(fig)


def _latent_plot(folder: Path, out: Path, run: str):
    data = np.load(folder / "latents.npz")
    z = data["z1"] - data["z1"].mean(0)
    if len(z) < 3 or z.shape[1] < 2:
        return
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    xy = z @ vt[:2].T
    keys = [k for k in data.files if k.startswith("label_") or k == "component"]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.8), squeeze=False)
    for key, ax in zip(keys, axes[0]):
        values = data[key].astype(str)
        for value in np.unique(values):
            sel = values == value
            ax.scatter(xy[sel, 0], xy[sel, 1], s=5, label=value)
        ax.set_title(key.replace("label_", ""))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"latents_{run}.png", dpi=120)
    plt.close(fig)


def _stability(table) -> list:
    """Agreement of GMM assignments between runs evaluated on the same segments."""
    found = []
    for _, r in table.iterrows():
        path = Path(r.folder) / "latents.npz"
        if path.exists():
            data = np.load(path)
            if "component" in data.files:
                found.append((r.run, data["segment"], data["component"]))
    out = []
    for i, (a, seg_a, comp_a) in enumerate(found):
        for b, seg_b, comp_b in found[i + 1:]:
            if np.array_equal(seg_a, seg_b):
                out.append(f"- {a} / {b}: adjusted Rand index {mode_stability(comp_a, comp_b):.2f}")
    return out


def _markdown(table: pd.DataFrame) -> str:
    def cell(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def make_report(experiments, out_dir="reports") -> Path:
    experiments, out = Path(experiments), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = results_table(experiments)
    if not len(table):
        raise RuntimeError(f"No evaluation found under {experiments}")
    table.to_csv(out / "results.csv", index=False)
    _compression_curve(table, out)
    scree = _scree_plots(experiments, out)
    for _, r in table.iterrows():
        folder = Path(r.folder)
        if (folder / "examples.npz").exists():
            _examples(folder, out, r.run)
            _amplitude(folder, out, r.run)
        if (folder / "latents.npz").exists():
            _latent_plot(folder, out, r.run)

    columns = [c for c in ("run", "method", "prior", "split", "dim_z1", "dim_z2", "dim_z3", "dim_total",
                           "compression_ratio", "dtw", "dtw_vs_baseline", "mse", "pcc", "nrmse", "active_z1",
                           "active_z2", "active_z3") if c in table]
    text = ["# dhvEEGNet results", "",
            "Lower DTW is better. Reconstruction quality alone does not show that the latents are "
            "interpretable, nor that the model detects anomalies.", "",
            "## All runs", "", _markdown(table[columns]), "",
            "## Compression against error", "", "![curve](compression_curve.png)", ""]
    if "dtw_vs_baseline" in table:
        rows = _decision_rows(table)
        ok = rows[(rows.method != "hveegnet") & (rows.dtw_vs_baseline <= MARGIN)]
        text += ["## Smallest model within the margin", ""]
        if len(ok):
            best = ok.sort_values("dim_total").iloc[0]
            text += [f"`{best.run}`: {best.dim_total} dimensions, DTW {best.dtw_vs_baseline:+.1%} "
                     "against the baseline."]
        else:
            text += [f"No compact configuration is within {MARGIN:.0%} of the baseline: read the whole curve."]
        text.append("")
    text += ["## Interpretation", ""]
    for _, r in table.iterrows():
        m = read_json(Path(r.folder) / "metrics.json")
        info = m.get("interpretation")
        if not info:
            continue
        text.append(f"### {r.run}")
        for name, probe in info["probes"].items():
            extra = f", AUROC {probe['auroc']:.2f}, AUPRC {probe['auprc']:.2f}" if "auroc" in probe else ""
            text.append(f"- probe {name}: balanced accuracy {probe['balanced_accuracy']:.2f}{extra}")
        if "mixture" in info:
            mix = info["mixture"]
            text.append(f"- GMM: {mix['occupied_components']}/{mix['components']} components occupied, "
                        f"entropy {mix['assignment_entropy']:.2f}")
            for name, value in mix["labels"].items():
                text.append(f"  - {name}: purity {value['purity']:.2f} (majority {value['majority_baseline']:.2f}),"
                            f" NMI {value['nmi']:.2f}")
        if (out / f"latents_{r.run}.png").exists():
            text += ["", f"![latents](latents_{r.run}.png)"]
        text.append("")
    stability = _stability(table)
    if stability:
        text += ["## Stability of the mixture modes", ""] + stability + [""]
    if scree:
        text += ["## Scree plots", ""] + [f"![scree]({name})" for name in scree] + [""]
    text += ["## Reconstructions", ""] + [f"![examples]({p.name})" for p in sorted(out.glob("examples_*.png"))]
    text += [""] + [f"![amplitude]({p.name})" for p in sorted(out.glob("amplitude_*.png"))]
    path = out / "report.md"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path
