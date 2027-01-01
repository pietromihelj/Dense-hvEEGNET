"""Reconstruction metrics on (N, C, T) arrays in microvolts. Each returns (N, C) unless noted."""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import hilbert

from ..losses.softdtw import dtw

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45),
         "high_gamma": (55, 95)}
EPS = 1e-12


def normalized_dtw(x, y, device="cpu", chunk=512):
    """DTW cost divided by the warping path length, as in the paper's evaluation."""
    n, c, t = x.shape
    a = torch.as_tensor(x.reshape(n * c, t), device=device)
    b = torch.as_tensor(y.reshape(n * c, t), device=device)
    cost, length = dtw(a, b, chunk=chunk)
    return (cost / length).reshape(n, c).cpu().numpy()


def pcc(x, y):
    xc = x - x.mean(-1, keepdims=True)
    yc = y - y.mean(-1, keepdims=True)
    return (xc * yc).sum(-1) / np.sqrt((xc ** 2).sum(-1) * (yc ** 2).sum(-1) + EPS)


def nrmse(x, y):
    """RMSE divided by the standard deviation of the original signal."""
    return np.sqrt(((x - y) ** 2).mean(-1)) / (x.std(-1) + EPS)


def _phases(x):
    return np.angle(hilbert(x - x.mean(-1, keepdims=True), axis=-1))


def phase_mae(x, y):
    """Mean absolute circular difference of the instantaneous phase (radians)."""
    return np.abs(np.angle(np.exp(1j * (_phases(x) - _phases(y))))).mean(-1)


def _off_diagonal_mae(a, b):
    c = a.shape[-1]
    mask = ~np.eye(c, dtype=bool)
    return np.abs(a - b)[:, mask].mean(-1)


def _corr_matrix(x):
    z = x - x.mean(-1, keepdims=True)
    z = z / np.sqrt((z ** 2).sum(-1, keepdims=True) + EPS)
    return z @ z.transpose(0, 2, 1)


def correlation_mae(x, y):
    """(N,): difference between the channel-by-channel correlation matrices."""
    return _off_diagonal_mae(_corr_matrix(x), _corr_matrix(y))


def _plv_matrix(x):
    u = np.exp(1j * _phases(x))
    return np.abs(u @ u.conj().transpose(0, 2, 1)) / x.shape[-1]


def plv_mae(x, y):
    """(N,): difference between the phase locking value matrices."""
    return _off_diagonal_mae(_plv_matrix(x), _plv_matrix(y))


def mean_amplitude(x):
    return np.abs(x - x.mean(-1, keepdims=True)).mean(-1)


def spectrum(x, sfreq):
    """Periodogram with a Hann window: frequencies, (N, C, F) power."""
    window = np.hanning(x.shape[-1])
    f = np.fft.rfftfreq(x.shape[-1], 1 / sfreq)
    p = np.abs(np.fft.rfft(x * window, axis=-1)) ** 2 / (sfreq * (window ** 2).sum())
    p[..., 1:-1] *= 2
    return f, p


def band_power(x, sfreq) -> dict:
    f, p = spectrum(x, sfreq)
    out = {}
    for name, (low, high) in BANDS.items():
        sel = (f >= low) & (f < high)
        if sel.any():
            out[name] = p[..., sel].sum(-1) * (f[1] - f[0])
    return out


def all_metrics(x, y, sfreq, device="cpu", dtw_chunk=512) -> dict:
    """x original, y reconstruction. Values are arrays of shape (N, C) or (N,)."""
    out = {
        "dtw": normalized_dtw(x, y, device, dtw_chunk),
        "pcc": pcc(x, y), "nrmse": nrmse(x, y), "phase_mae": phase_mae(x, y),
        "corr_mae": correlation_mae(x, y), "plv_mae": plv_mae(x, y),
        "amplitude_original": mean_amplitude(x), "amplitude_reconstructed": mean_amplitude(y),
    }
    px, py = band_power(x, sfreq), band_power(y, sfreq)
    for band in px:
        out[f"band_{band}_rel_error"] = np.abs(px[band] - py[band]) / (px[band] + EPS)
    return out
