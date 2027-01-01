"""Baseline hvEEGNet: convolutional latent maps, NVAE-style hierarchy, as in the authors' code.

z1 (top, shape of h1):  q = E1(h1),               p = N(0, I)
z2 (shape of h2):       p = P2(d_sc),             q = p + delta(Phi(d_sc, h2))
z3 (shape of h3):       p = P3(d_sp),             q = p + delta(Phi(d_sp, h3))
"""
from __future__ import annotations

import torch
from torch import nn

from .common import Latent, ModelOutput, reparameterize
from .eegnet import Combine, Decoder, Encoder, feature_shapes


class SampleHead(nn.Module):
    """ELU then 1x1 convolution doubling the depth: first half mean, second half log-variance."""

    def __init__(self, depth: int):
        super().__init__()
        self.map = nn.Sequential(nn.ELU(), nn.Conv2d(depth, 2 * depth, 1))

    def forward(self, x):
        return self.map(x).chunk(2, dim=1)


class HvEEGNet(nn.Module):
    def __init__(self, m: dict, n_channels: int, n_samples: int):
        super().__init__()
        self.shapes = feature_shapes(m, n_channels, n_samples)
        f1, f2 = self.shapes["h3"][0], self.shapes["h1"][0]
        self.encoder = Encoder(m, n_channels)
        self.decoder = Decoder(m, n_channels)
        self.head1 = SampleHead(f2)
        self.phi1 = Combine(f2, f2, f2)          # Phi(0, z1), present in the authors' code
        self.prior2, self.prior3 = SampleHead(f2), SampleHead(f1)
        self.mix2, self.mix3 = Combine(f2, f2, f2), Combine(f1, f1, f1)
        self.post2, self.post3 = SampleHead(f2), SampleHead(f1)
        self.phi2, self.phi3 = Combine(f2, f2, f2), Combine(f1, f1, f1)

    def _conditional(self, state, h, prior_head, mix, post_head, sample):
        mu_p, lv_p = prior_head(state)
        delta_mu, delta_lv = post_head(mix(state, h))
        mu_q, lv_q = mu_p + delta_mu, lv_p + delta_lv
        z = reparameterize(mu_q, lv_q) if sample else mu_q
        return Latent(z, mu_q, lv_q, mu_p, lv_p)

    def forward(self, x, sample: bool | None = None, feature_hook=None) -> ModelOutput:
        """``sample`` defaults to the training flag. ``feature_hook(name, h)`` may
        replace a feature before it reaches its latent head (post-hoc PCA)."""
        sample = self.training if sample is None else sample
        h1, h2, h3 = self.encoder(x)
        features = {"h1": h1, "h2": h2, "h3": h3}
        if feature_hook is not None:
            features = {name: feature_hook(name, value) for name, value in features.items()}

        mu, lv = self.head1(features["h1"])
        z1 = Latent(reparameterize(mu, lv) if sample else mu, mu, lv,
                    torch.zeros_like(mu), torch.zeros_like(lv))
        d = self.decoder.dec_sc(self.phi1(torch.zeros_like(z1.z), z1.z))
        z2 = self._conditional(d, features["h2"], self.prior2, self.mix2, self.post2, sample)
        d = self.decoder.dec_sp(self.phi2(d, z2.z))
        z3 = self._conditional(d, features["h3"], self.prior3, self.mix3, self.post3, sample)
        x_hat = self.decoder.dec_te(self.phi3(d, z3.z))
        return ModelOutput(x_hat, {"z1": z1, "z2": z2, "z3": z3}, features)
