"""PCA, checkpoints, resume and a short end-to-end sweep on synthetic data."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from sklearn.decomposition import PCA

from dhveegnet.config import apply_overrides, load_config
from dhveegnet.interpretation.pca import fit_pca
from dhveegnet.models.build import build_model, load_checkpoint
from dhveegnet.models.compress import Compressor, Expander, load_pca
from dhveegnet.training.orchestrator import load_sweep, run_sweep, suggest_points
from dhveegnet.training.trainer import train


def test_flat_pca_matches_sklearn_and_initialises_the_model():
    h = torch.randn(200, 4, 1, 10) @ torch.diag(torch.linspace(3, 0.1, 10))
    levels = fit_pca([{"h1": h[:90]}, {"h1": h[90:]}], {"h1": "flat"})
    ref = PCA(5).fit(h.flatten(1).numpy())
    np.testing.assert_allclose(levels["h1"]["all"]["explained"][:5], ref.explained_variance_ratio_, rtol=1e-4)
    spec = {"layout": "flat", "dim": 5}
    enc, dec = Compressor((4, 1, 10), spec, "pca", 0), Expander((4, 1, 10), spec, "pca", 0)
    load_pca(enc, dec, levels["h1"], frozen=True)
    ref_rec = ref.inverse_transform(ref.transform(h.flatten(1).numpy()))
    np.testing.assert_allclose(dec(enc(h)).flatten(1).numpy(), ref_rec, rtol=1e-3, atol=1e-3)
    assert not any(p.requires_grad for p in enc.parameters())


def test_randomised_pca_for_long_vectors(monkeypatch):
    import dhveegnet.interpretation.pca as module

    monkeypatch.setattr(module, "EXACT_LIMIT", 10)
    low_rank = torch.randn(300, 3) @ torch.randn(3, 200)
    levels = fit_pca([{"h1": low_rank.reshape(300, 2, 1, 100)}], {"h1": "flat"}, max_components=8)
    assert levels["h1"]["all"]["cumulative"][2] == pytest.approx(1.0, abs=1e-6)
    assert levels["h1"]["all"]["needed"]["0.99"] <= 3


def test_matrix_pca_recovers_a_low_rank_matrix():

    u, v = torch.randn(12, 2), torch.randn(2, 30)
    h = (u @ torch.randn(50, 2, 2) @ v).reshape(50, 3, 4, 30)
    levels = fit_pca([{"h3": h}], {"h3": "matrix"})
    spec = {"layout": "matrix", "rows": 3, "cols": 3}      # rank 2 plus the removed row mean
    enc, dec = Compressor((3, 4, 30), spec, "pca", 0), Expander((3, 4, 30), spec, "pca", 0)
    load_pca(enc, dec, levels["h3"], frozen=True)
    torch.testing.assert_close(dec(enc(h)), h, rtol=1e-3, atol=1e-3)


def small_config(tmp_path, **extra):
    base = load_config("configs/synthetic.yaml", {
        "data.cache": str(tmp_path / "cache"), "experiment.dir": str(tmp_path / "exp"),
        "data.synthetic": {"n_subjects": 8, "n_channels": 4, "seconds": 1.6},
        "data.segment_seconds": 0.4, "model.kernel_temporal": 16, "model.kernel_separable": 8,
        "training.epochs": 1, "training.plot_every": 1,
        "model.latents.z1": {"layout": "flat", "dim": 4},
        "model.latents.z2": {"layout": "matrix", "rows": 2, "cols": 4},
        "model.latents.z3": {"layout": "matrix", "rows": 4, "cols": 4}})
    return apply_overrides(base, extra)


def test_checkpoint_reload_and_resume(tmp_path):
    from dhveegnet.data.prepare import prepare

    cfg = small_config(tmp_path, **{"experiment.name": "r"})
    prepare(cfg)
    train(cfg)
    folder = tmp_path / "exp" / "r"
    for name in ("best.pt", "last.pt", "metrics.csv", "config.yaml", "status.json", "train_summary.json"):
        assert (folder / name).exists(), name
    model, ckpt = load_checkpoint(folder / "last.pt")
    again, _ = load_checkpoint(folder / "last.pt")
    x = torch.randn(2, 1, 4, 100)
    with torch.no_grad():
        torch.testing.assert_close(model(x).x_hat, again(x).x_hat)
    assert ckpt["epoch"] == 1 and ckpt["channels"] and ckpt["code"]
    more = apply_overrides(cfg, {"training.epochs": 2})
    assert train(more)["epochs"] == 2
    with pytest.raises(RuntimeError, match="different data/model/loss"):
        train(apply_overrides(more, {"loss.beta": 0.5}))


def test_training_never_falls_back_to_cpu(tmp_path):
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    with pytest.raises(RuntimeError, match="No NVIDIA GPU"):
        train(small_config(tmp_path, **{"training.device": "cuda"}))


def test_sweep_end_to_end(tmp_path):
    cfg = small_config(tmp_path)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(cfg))
    sweep = {"base_config": [str(tmp_path / "base.yaml")], "experiment": "s", "pca": {"max_components": 32},
             "points": {"p": {k: cfg["model"]["latents"][k] for k in ("z1", "z2", "z3")}},
             "methods": ["mlp", "pca_posthoc", "linear", "pca_fixed"], "priors": ["gaussian", "gmm"]}
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(sweep))
    status = run_sweep(tmp_path / "sweep.yaml")
    assert [s["state"] for s in status] == ["done"] * len(status), status
    order = [s["run"] for s in status]
    assert order.index("pca_posthoc_p") < order.index("pca_fixed_gaussian_p") < \
        order.index("linear_gaussian_p") < order.index("mlp_gaussian_p")
    report = tmp_path / "exp" / "s" / "report"
    assert (report / "report.md").exists() and (report / "compression_curve.png").exists()
    # PCA weights stay frozen through training.
    fixed, _ = load_checkpoint(tmp_path / "exp" / "s" / "pca_fixed_gaussian_p" / "last.pt")
    pca = torch.load(tmp_path / "exp" / "s" / "pca" / "pca.pt", weights_only=False)["levels"]
    torch.testing.assert_close(fixed.encode_z["z1"].mean.flat.weight, pca["h1"]["basis"][:4])
    scree = yaml.safe_load((tmp_path / "exp" / "s" / "pca" / "scree.json").read_text())
    points = suggest_points(scree, {"z1": "flat", "z2": "matrix", "z3": "matrix"})
    assert set(points) == {"below", "p80", "p90", "p95", "p99", "above"}


def test_stage_sweeps_are_valid():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "configs" / "stages").glob("*.yaml"))
    assert len(files) == 5
    for path in files:
        sweep = load_sweep(path)
        base = load_config([root / p for p in sweep["base_config"]])
        assert sweep["experiment"] == "sweep_lemon"
        for latents in sweep["points"].values():
            apply_overrides(base, {"model.type": "dhveegnet", **{f"model.latents.{z}": v for z, v in latents.items()}})


def test_tuab_configs_are_valid():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "configs" / "tuab").glob("*.yaml"))
    assert len(files) == 3
    for path in files:
        cfg = load_config([root / "configs" / "tuab.yaml", path])
        assert cfg["data"]["dataset"] == "tuab" and cfg["model"]["type"] == "dhveegnet"
