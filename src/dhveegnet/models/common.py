from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Latent:
    z: torch.Tensor
    mu: torch.Tensor        # posterior
    logvar: torch.Tensor
    mu_p: torch.Tensor      # conditional prior
    logvar_p: torch.Tensor


@dataclass
class ModelOutput:
    x_hat: torch.Tensor
    latents: dict
    features: dict


def reparameterize(mu, logvar):
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
