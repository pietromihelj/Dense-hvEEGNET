"""Training loss: (soft-DTW and/or squared error), summed over channels, + beta * KL over levels."""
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


def reconstruction_terms(x, x_hat, cfg_loss: dict) -> dict:
    """x, x_hat: (B, 1, C, T). Unweighted terms, each (B,), summed over channels.

    ``mse`` is the mean squared error times T, i.e. the sum over time: the cost of
    the diagonal alignment, directly comparable with soft-DTW. A term with weight
    zero is not computed.
    """
    b, _, c, t = x.shape
    terms = {}
    if cfg_loss["dtw_weight"]:
        values = soft_dtw(x_hat.reshape(b * c, t), x.reshape(b * c, t), gamma=cfg_loss["gamma"],
                          chunk=cfg_loss["dtw_chunk"], backend=cfg_loss.get("dtw_backend", "auto"))
        terms["dtw"] = values.reshape(b, c).sum(1)
    if cfg_loss["mse_weight"]:
        terms["mse"] = ((x - x_hat) ** 2).sum(dim=(1, 2, 3))
    return terms


def total_loss(model, x, output, cfg_loss: dict):
    terms = {k: v.mean() for k, v in reconstruction_terms(x, output.x_hat, cfg_loss).items()}
    recon = sum(cfg_loss[f"{k}_weight"] * v for k, v in terms.items())
    kls = {k: v.mean() for k, v in kl_terms(output, getattr(model, "gmm", None)).items()}
    kl = sum(kls.values())
    loss = recon + cfg_loss["beta"] * kl
    parts = {"loss": loss.detach(), "recon": recon.detach(), "kl": kl.detach()}
    parts.update({f"recon_{k}": v.detach() for k, v in terms.items()})
    parts.update({f"kl_{k}": v.detach() for k, v in kls.items()})
    return loss, parts
