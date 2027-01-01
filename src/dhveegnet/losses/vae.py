"""Training loss: soft-DTW per channel summed over channels + beta * KL summed over levels."""
from __future__ import annotations

import torch

from ..models.priors import log_normal
from .softdtw import soft_dtw


def gaussian_kl(mu, logvar, mu_p, logvar_p):
    """KL(q || p) per element, diagonal Gaussians."""
    return 0.5 * (logvar_p - logvar + (torch.exp(logvar) + (mu - mu_p) ** 2) * torch.exp(-logvar_p) - 1.0)


def kl_terms(output, gmm=None) -> dict:
    """{level: (B,)} KL summed over the dimensions of that level."""
    out = {}
    for name, lat in output.latents.items():
        if name == "z1" and gmm is not None:
            # No closed form against a mixture: one-sample Monte Carlo estimate.
            out[name] = log_normal(lat.z, lat.mu, lat.logvar).sum(1) - gmm.log_prob(lat.z)
        else:
            out[name] = gaussian_kl(lat.mu, lat.logvar, lat.mu_p, lat.logvar_p).flatten(1).sum(1)
    return out


def reconstruction_loss(x, x_hat, kind: str, gamma: float, chunk: int):
    """x, x_hat: (B, 1, C, T). Returns (B,): sum over channels."""
    b, _, c, t = x.shape
    if kind == "mse":  # declared ablation only
        return ((x - x_hat) ** 2).mean(dim=-1).sum(dim=(1, 2))
    values = soft_dtw(x_hat.reshape(b * c, t), x.reshape(b * c, t), gamma=gamma, chunk=chunk)
    return values.reshape(b, c).sum(1)


def total_loss(model, x, output, cfg_loss: dict):
    recon = reconstruction_loss(x, output.x_hat, cfg_loss["reconstruction"], cfg_loss["gamma"],
                                cfg_loss["dtw_chunk"]).mean()
    kls = {k: v.mean() for k, v in kl_terms(output, getattr(model, "gmm", None)).items()}
    kl = sum(kls.values())
    loss = recon + cfg_loss["beta"] * kl
    parts = {"loss": loss.detach(), "recon": recon.detach(), "kl": kl.detach()}
    parts.update({f"kl_{k}": v.detach() for k, v in kls.items()})
    return loss, parts
