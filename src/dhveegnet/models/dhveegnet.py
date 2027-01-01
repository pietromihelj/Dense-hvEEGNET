"""dhvEEGNet: compact, hierarchical, conditioned bottleneck (project scheme).

    h3 = TE(x), h2 = SP(h3), h1 = SC(h2)
    z1 ~ E1(h1)
    z2 ~ E2(h2, z1)
    z3 ~ E3(h3, z1, z2)
    x_hat = DecTE(Phi3(DecSP(Phi2(DecSC(D1(z1)), D2(z2))), D3(z3)))

Priors: p(z1) = N(0, I) or a GMM; p(z2|z1) from DecSC's output; p(z3|z1,z2) from
DecSP's output. No encoder feature reaches the decoder except through z.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import Latent, ModelOutput, reparameterize
from .compress import Compressor, Expander, check_spec, latent_size
from .eegnet import Combine, Decoder, Encoder, feature_shapes
from .priors import GMMPrior

LEVELS = ("z1", "z2", "z3")
FEATURE_OF = {"z1": "h1", "z2": "h2", "z3": "h3"}
_LOGVAR_INIT = -4.0


def _zero_linear(n_in, n_out) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Encode(nn.Module):
    """E_l: mean = compressor(h) + A z_prev ; logvar likewise.

    The conditioning terms start at zero, so with PCA weights the mean is exactly
    the PCA projection before training.
    """

    def __init__(self, shape, spec, kind, hidden, n_condition):
        super().__init__()
        self.mean = Compressor(shape, spec, kind, hidden)
        self.logvar = Compressor(shape, spec, "linear", hidden)
        size = latent_size(spec)
        self.logvar_bias = nn.Parameter(torch.full((size,), _LOGVAR_INIT))
        with torch.no_grad():
            for p in self.logvar.parameters():
                p.mul_(0.01)
        self.condition = _zero_linear(n_condition, 2 * size) if n_condition else None

    def forward(self, h, previous):
        mu, logvar = self.mean(h), self.logvar(h) + self.logvar_bias
        if self.condition is not None:
            d_mu, d_logvar = self.condition(torch.cat(previous, dim=1)).chunk(2, dim=1)
            mu, logvar = mu + d_mu, logvar + d_logvar
        return mu, logvar.clamp(-12.0, 8.0)


class ConditionalPrior(nn.Module):
    """p(z_l | z_<l) computed from the decoder state, which depends only on z_<l."""

    def __init__(self, shape, spec):
        super().__init__()
        self.mean = Compressor(shape, spec, "linear", 0)
        self.logvar = Compressor(shape, spec, "linear", 0)
        with torch.no_grad():
            for p in list(self.mean.parameters()) + list(self.logvar.parameters()):
                p.mul_(0.1)

    def forward(self, state):
        state = nn.functional.elu(state)
        return self.mean(state), self.logvar(state).clamp(-12.0, 8.0)


class DhvEEGNet(nn.Module):
    def __init__(self, m: dict, n_channels: int, n_samples: int):
        super().__init__()
        self.shapes = feature_shapes(m, n_channels, n_samples)
        self.specs = m["latents"]
        kind, hidden = m["bottleneck"], m["mlp_hidden"]
        f1, f2 = self.shapes["h3"][0], self.shapes["h1"][0]
        for name in LEVELS:
            check_spec(name, self.specs[name], self.shapes[FEATURE_OF[name]])
        sizes = [latent_size(self.specs[n]) for n in LEVELS]

        self.encoder = Encoder(m, n_channels)
        self.decoder = Decoder(m, n_channels)
        self.encode_z = nn.ModuleDict({
            name: Encode(self.shapes[FEATURE_OF[name]], self.specs[name], kind, hidden, sum(sizes[:i]))
            for i, name in enumerate(LEVELS)})
        self.expand_z = nn.ModuleDict({
            name: Expander(self.shapes[FEATURE_OF[name]], self.specs[name], kind, hidden) for name in LEVELS})
        # DecSC outputs the shape of h2 and DecSP the shape of h3.
        self.prior2 = ConditionalPrior(self.shapes["h2"], self.specs["z2"])
        self.prior3 = ConditionalPrior(self.shapes["h3"], self.specs["z3"])
        self.phi2, self.phi3 = Combine(f2, f2, f2), Combine(f1, f1, f1)
        self.gmm = GMMPrior(sizes[0], m["gmm_components"]) if m["prior"] == "gmm" else None

    def forward(self, x, sample: bool | None = None, feature_hook=None) -> ModelOutput:
        sample = self.training if sample is None else sample
        h1, h2, h3 = self.encoder(x)
        features = {"h1": h1, "h2": h2, "h3": h3}
        if feature_hook is not None:
            features = {name: feature_hook(name, value) for name, value in features.items()}

        def draw(mu, logvar):
            return reparameterize(mu, logvar) if sample else mu

        mu, lv = self.encode_z["z1"](features["h1"], [])
        z1 = Latent(draw(mu, lv), mu, lv, torch.zeros_like(mu), torch.zeros_like(lv))
        d = self.decoder.dec_sc(self.expand_z["z1"](z1.z))

        mu_p, lv_p = self.prior2(d)
        mu, lv = self.encode_z["z2"](features["h2"], [z1.z])
        z2 = Latent(draw(mu, lv), mu, lv, mu_p, lv_p)
        d = self.decoder.dec_sp(self.phi2(d, self.expand_z["z2"](z2.z)))

        mu_p, lv_p = self.prior3(d)
        mu, lv = self.encode_z["z3"](features["h3"], [z1.z, z2.z])
        z3 = Latent(draw(mu, lv), mu, lv, mu_p, lv_p)
        x_hat = self.decoder.dec_te(self.phi3(d, self.expand_z["z3"](z3.z)))
        return ModelOutput(x_hat, {"z1": z1, "z2": z2, "z3": z3}, features)

    def decode(self, z1, z2, z3):
        d = self.decoder.dec_sc(self.expand_z["z1"](z1))
        d = self.decoder.dec_sp(self.phi2(d, self.expand_z["z2"](z2)))
        return self.decoder.dec_te(self.phi3(d, self.expand_z["z3"](z3)))
