"""Small EEG-like recordings for tests: 1/f noise plus rhythms that depend on the metadata."""
from __future__ import annotations

import numpy as np

from .recording import Recording


def channel_names(n: int) -> list:
    return [f"CH{i + 1:02d}" for i in range(n)]


def make_recording(subject: int, condition: str, n_channels: int, seconds: float, sfreq: float) -> Recording:
    age_group = "young" if subject % 2 == 0 else "old"
    sex = "F" if (subject // 2) % 2 == 0 else "M"
    rng = np.random.default_rng(1000 * subject + (condition == "EO"))
    n = int(round(seconds * sfreq))
    t = np.arange(n) / sfreq
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    spectrum = rng.normal(size=(n_channels, freqs.size)) + 1j * rng.normal(size=(n_channels, freqs.size))
    pink = np.fft.irfft(spectrum / np.maximum(freqs, 1.0), n=n)
    pink *= 5.0 / (pink.std(axis=1, keepdims=True) + 1e-9)
    alpha_amp = (12.0 if condition == "EC" else 3.0) * (1.0 if age_group == "young" else 0.6)
    weights = np.linspace(0.3, 1.0, n_channels)[:, None]
    alpha = alpha_amp * weights * np.sin(2 * np.pi * (10 + rng.normal(0, 0.4)) * t + rng.uniform(0, 6.28))
    data = (pink + alpha).astype(np.float32)
    return Recording(data=data, sfreq=sfreq, ch_names=channel_names(n_channels), subject=f"syn{subject:03d}",
                     recording_id=f"syn{subject:03d}_{condition}",
                     meta={"condition": condition, "age_group": age_group, "sex": sex,
                           "age": 25.0 if age_group == "young" else 68.0, "class": "healthy"})


def index(cfg_data: dict) -> list[dict]:
    syn = cfg_data["synthetic"]
    return [{"subject": f"syn{s:03d}", "recording_id": f"syn{s:03d}_{c}",
             "args": (s, c, syn["n_channels"], syn["seconds"], cfg_data["sfreq"]),
             "meta": {"condition": c, "age_group": "young" if s % 2 == 0 else "old", "class": "healthy",
                      "sex": "F" if (s // 2) % 2 == 0 else "M"}}
            for s in range(syn["n_subjects"]) for c in ("EC", "EO")]


def load(item) -> Recording:
    return make_recording(*item["args"])
