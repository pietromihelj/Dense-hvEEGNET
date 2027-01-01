from __future__ import annotations

import torch

from .compress import load_pca
from .dhveegnet import FEATURE_OF, LEVELS, DhvEEGNet
from .hveegnet import HvEEGNet


def build_model(cfg: dict, n_channels: int, n_samples: int, initialise: bool = True):
    """``initialise=False`` builds the bare architecture (used when loading a checkpoint)."""
    m = cfg["model"]
    if m["type"] == "hveegnet":
        return HvEEGNet(m, n_channels, n_samples)
    model = DhvEEGNet(m, n_channels, n_samples)
    if initialise:
        if m["init_from"]:
            transfer_from_baseline(model, m["init_from"])
        if m["bottleneck"] == "pca":
            pca = torch.load(m["pca_file"], map_location="cpu", weights_only=False)
            for z in LEVELS:
                load_pca(model.encode_z[z].mean, model.expand_z[z], pca["levels"][FEATURE_OF[z]], m["pca_frozen"])
    if not m["train_trunk"]:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    return model


def transfer_from_baseline(model: DhvEEGNet, checkpoint) -> None:
    """Copy trunk, decoder blocks and Phi2/Phi3 from a trained hvEEGNet."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    prefixes = ("encoder.", "decoder.", "phi2.", "phi3.")
    wanted = {k: v for k, v in state.items() if k.startswith(prefixes)}
    missing, unexpected = model.load_state_dict(wanted, strict=False)
    not_loaded = [k for k in missing if k.startswith(prefixes)]
    if unexpected or not_loaded:
        raise RuntimeError(f"Baseline checkpoint does not match: {unexpected or not_loaded}")


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from a training checkpoint. Returns (model, checkpoint)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"], ckpt["n_channels"], ckpt["n_samples"], initialise=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def count_parameters(model) -> dict:
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
