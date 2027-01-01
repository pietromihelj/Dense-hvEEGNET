"""Gaussian mixture prior with diagonal components, learned with the model."""
from __future__ import annotations

import math

import torch
from torch import nn


def log_normal(z, mu, logvar):
    return -0.5 * (math.log(2 * math.pi) + logvar + (z - mu) ** 2 * torch.exp(-logvar))


class GMMPrior(nn.Module):
    def __init__(self, dim: int, components: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(components))
        self.means = nn.Parameter(0.5 * torch.randn(components, dim))
        self.logvars = nn.Parameter(torch.zeros(components, dim))

    def component_log_prob(self, z):
        """(B, K): log pi_k + log N(z; mu_k, var_k)."""
        lp = log_normal(z[:, None, :], self.means, self.logvars).sum(-1)
        return lp + torch.log_softmax(self.logits, 0)

    def log_prob(self, z):
        return torch.logsumexp(self.component_log_prob(z), dim=1)

    def responsibilities(self, z):
        return torch.softmax(self.component_log_prob(z), dim=1)
