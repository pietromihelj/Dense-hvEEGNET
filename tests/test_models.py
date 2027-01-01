import pytest
import torch

from conftest import tiny
from dhveegnet.models.build import build_model

KINDS = ["hveegnet", "pca", "linear", "mlp"]


def make(kind, channels=8, samples=100, **extra):
    overrides = {"model.type": "hveegnet" if kind == "hveegnet" else "dhveegnet", **extra}
    if kind != "hveegnet":
        overrides["model.bottleneck"] = kind
        if kind == "pca":
            overrides["model.pca_file"] = "unused"
    return build_model(tiny(**overrides), channels, samples, initialise=False)


@pytest.mark.parametrize("channels", [19, 22, 61, 62])
@pytest.mark.parametrize("kind", ["hveegnet", "linear", "mlp"])
def test_shapes_for_any_channel_count(channels, kind):
    model = make(kind, channels, 1000).eval()
    x = torch.randn(2, 1, channels, 1000)
    with torch.no_grad():
        out = model(x)
    assert out.x_hat.shape == x.shape
    assert out.features["h1"].shape == (2, 16, 1, 100)
    assert out.features["h2"].shape == (2, 16, 1, 1000)
    assert out.features["h3"].shape == (2, 8, channels, 1000)
    if kind == "hveegnet":
        assert out.latents["z1"].z.shape == (2, 16, 1, 100)
        assert out.latents["z2"].z.shape == (2, 16, 1, 1000)
        assert out.latents["z3"].z.shape == (2, 8, channels, 1000)
    else:
        assert [out.latents[k].z.shape[1] for k in ("z1", "z2", "z3")] == [6, 24, 35]


def test_paper_parameter_count_trunk_22_channels():
    model = make("hveegnet", 22, 1000)
    encoder = sum(p.numel() for p in model.encoder.parameters())
    # temporal 1024+16, spatial 352+32, separable 512+256+32
    assert encoder == 2224


@pytest.mark.parametrize("kind", KINDS)
def test_backward_reaches_every_trainable_parameter(kind):
    model = make(kind).train()
    x = torch.randn(3, 1, 8, 100)
    out = model(x)
    (out.x_hat.pow(2).mean() + sum(l.mu.pow(2).mean() + l.logvar.mean() + l.mu_p.sum() + l.logvar_p.sum()
                                   for l in out.latents.values())).backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert dead == []


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_hierarchy_is_conditioned(kind):
    model = make(kind).eval()
    with torch.no_grad():
        for level in ("z2", "z3"):       # conditioning starts at zero, make it active
            torch.nn.init.normal_(model.encode_z[level].condition.weight, std=0.1)
        x = torch.randn(2, 1, 8, 100)
        base = model(x)
        first = model.encode_z["z1"].mean.flat
        (first[-1] if kind == "mlp" else first).weight.add_(1.0)       # change z1 only
        changed = model(x)
    for level in ("z2", "z3"):
        assert not torch.allclose(base.latents[level].mu, changed.latents[level].mu), level
        assert not torch.allclose(base.latents[level].mu_p, changed.latents[level].mu_p), level


def test_no_skip_connection_around_the_bottleneck():
    """The output is a function of (z1, z2, z3) only."""
    model = make("linear").eval()
    x = torch.randn(2, 1, 8, 100)
    with torch.no_grad():
        out = model(x)
        again = model.decode(*(out.latents[k].z for k in ("z1", "z2", "z3")))
        torch.testing.assert_close(out.x_hat, again)
        for parameter in model.encode_z.parameters():
            parameter.zero_()
        a = model(x).x_hat
        b = model(torch.randn_like(x)).x_hat
    torch.testing.assert_close(a, b)


def test_oversized_latent_is_rejected():
    with pytest.raises(ValueError, match="does not fit"):
        make("linear", **{"model.latents.z2": {"layout": "matrix", "rows": 17, "cols": 4}})


def test_gmm_prior():
    model = make("linear", **{"model.prior": "gmm", "model.gmm_components": 3})
    resp = model.gmm.responsibilities(torch.randn(5, 6))
    assert resp.shape == (5, 3)
    torch.testing.assert_close(resp.sum(1), torch.ones(5))
