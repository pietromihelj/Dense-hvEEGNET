"""Reconstruction metrics on (N, C, T) arrays in microvolts. Each returns (N, C) unless noted."""
from __future__ import annotations

import numpy as np
import pywt
import torch
from scipy.signal import butter, hilbert, sosfiltfilt

from ..losses.softdtw import dtw

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45),
         "high_gamma": (55, 95)}
# Phase metrics: the bands of Pietro's Bachelor thesis, plus gamma up to the LEMON low-pass.
PHASE_BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "low_beta": (13, 20),
               "high_beta": (20, 30), "gamma": (30, 45)}
WAVELET = "cmor1.5-1.0"                                      # complex Morlet, as in the thesis
THESIS_FREQS = np.logspace(0, np.log10(30), 60)              # 1-30 Hz
PHASE_FREQS = np.concatenate([THESIS_FREQS, np.logspace(np.log10(30), np.log10(45), 10)[1:]])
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


def phase_mae(x, y, sfreq) -> dict:
    """Absolute circular difference of the Morlet wavelet phase, averaged per band.

    ``phase_mae`` is the mean over the 60 frequencies between 1 and 30 Hz used in
    the thesis; ``phase_mae_<band>`` splits by band. Arrays (N, C), radians.
    """
    scales = pywt.central_frequency(WAVELET) * sfreq / PHASE_FREQS
    per_freq = []
    for start in range(0, len(scales), 10):   # a few scales at a time: pywt reuses the signal FFT
        block = scales[start:start + 10]
        a, _ = pywt.cwt(x, block, WAVELET, sampling_period=1 / sfreq, method="fft", axis=-1)
        b, _ = pywt.cwt(y, block, WAVELET, sampling_period=1 / sfreq, method="fft", axis=-1)
        per_freq.append(np.abs(np.angle(a * np.conj(b))).mean(-1))
    per_freq = np.concatenate(per_freq)                             # (F, N, C)
    n_thesis = len(THESIS_FREQS)
    out = {"phase_mae": per_freq[:n_thesis].mean(0)}
    for name, (low, high) in PHASE_BANDS.items():
        # the band edges are open above, except that 30 Hz closes the thesis range
        top = PHASE_FREQS <= high + 1e-9 if name == "high_beta" else PHASE_FREQS < high - 1e-9
        bottom = PHASE_FREQS > low + 1e-9 if name == "gamma" else PHASE_FREQS >= low - 1e-9
        out[f"phase_mae_{name}"] = per_freq[top & bottom].mean(0)
    return out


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
    u = np.exp(1j * np.angle(hilbert(x, axis=-1)))
    return np.abs(u @ u.conj().transpose(0, 2, 1)) / x.shape[-1]


def plv_mae(x, y, sfreq) -> dict:
    """Difference between the channel-by-channel phase locking value matrices, per band.

    Both signals are band-passed (4th order Butterworth, zero phase) before the
    Hilbert transform. ``plv_mae`` is the mean of the bands up to 30 Hz. Arrays (N,).
    """
    out = {}
    for name, band in PHASE_BANDS.items():
        if band[1] >= sfreq / 2:
            continue
        sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
        out[f"plv_mae_{name}"] = _off_diagonal_mae(_plv_matrix(sosfiltfilt(sos, x, axis=-1)),
                                                   _plv_matrix(sosfiltfilt(sos, y, axis=-1)))
    low = [v for k, v in out.items() if k != "plv_mae_gamma"]
    return {"plv_mae": np.mean(low, axis=0), **out}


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
        "pcc": pcc(x, y), "nrmse": nrmse(x, y), "corr_mae": correlation_mae(x, y),
        "amplitude_original": mean_amplitude(x), "amplitude_reconstructed": mean_amplitude(y),
        **phase_mae(x, y, sfreq), **plv_mae(x, y, sfreq),
    }
    out["amplitude_abs_diff"] = np.abs(out["amplitude_original"] - out["amplitude_reconstructed"])
    px, py = band_power(x, sfreq), band_power(y, sfreq)
    for band in px:
        out[f"band_{band}_rel_error"] = np.abs(px[band] - py[band]) / (px[band] + EPS)
    return out
