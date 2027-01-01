import warnings

import pytest
import torch

from dhveegnet.config import load_config

warnings.filterwarnings("ignore", message="Using padding='same'")


def tiny(channels=8, samples=100, **overrides):
    base = {
        "model.latents.z1": {"layout": "flat", "dim": 6},
        "model.latents.z2": {"layout": "matrix", "rows": 4, "cols": 6},
        "model.latents.z3": {"layout": "matrix", "rows": 5, "cols": 7},
        "training.device": "cpu",
    }
    base.update(overrides)
    return load_config(overrides=base)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
