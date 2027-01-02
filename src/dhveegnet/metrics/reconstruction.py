"""Reconstruction metrics on (N, C, T) arrays in microvolts. Each returns (N, C) unless noted."""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import butter, sosfreqz

from ..losses.softdtw import dtw

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45),
         "high_gamma": (55, 95)}
# PLV bands: those of Pietro's Bachelor thesis, plus gamma up to the LEMON low-pass.
PLV_BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "low_beta": (13, 20),
             "high_beta": (20, 30), "gamma": (30, 45)}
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


def _band_gain(band, sfreq, n):
    """Gain of the zero-phase 4th order Butterworth band-pass on an n-point FFT, one-sided.

    |H|^2 is what filtering forwards and backwards applies. Positive frequencies
    are doubled and negative ones removed, so the inverse FFT is the analytic
    (Hilbert) signal of the filtered one.
    """
    sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    freqs = np.fft.fftfreq(n, 1 / sfreq)
    gain = np.abs(sosfreqz(sos, worN=np.abs(freqs), fs=sfreq)[1]) ** 2
    gain[freqs > 0] *= 2
    gain[freqs < 0] = 0
    return gain


def _plv_matrix(spectrum, gain, pad, t):
    analytic = torch.fft.ifft(spectrum * gain)[..., pad:pad + t]
    u = analytic / analytic.abs().clamp_min(EPS)
    return (u @ u.conj().transpose(1, 2)).abs() / t


def plv_mae(x, y, sfreq, device="cpu") -> dict:
    """Difference between the channel-by-channel phase locking value matrices, per band.

    PyTorch, on ``device``: band-pass and Hilbert transform are one multiplication
    in the frequency domain. ``plv_mae`` is the mean of the bands up to 30 Hz.
    Arrays (N,).
    """
    t = x.shape[-1]
    pad = t - 1                              # odd extension, to keep the edges out of the window
    def spectrum_of(a):
        a = torch.as_tensor(a, device=device, dtype=torch.float32)
        left = 2 * a[..., :1] - a[..., 1:pad + 1].flip(-1)
        right = 2 * a[..., -1:] - a[..., -pad - 1:-1].flip(-1)
        return torch.fft.fft(torch.cat([left, a, right], dim=-1))

    sx, sy = spectrum_of(x), spectrum_of(y)
    off = ~torch.eye(x.shape[1], dtype=torch.bool, device=device)
    out = {}
    for name, band in PLV_BANDS.items():
        if band[1] >= sfreq / 2:
            continue
        gain = torch.as_tensor(_band_gain(band, sfreq, sx.shape[-1]), device=device, dtype=torch.float32)
        diff = (_plv_matrix(sx, gain, pad, t) - _plv_matrix(sy, gain, pad, t)).abs()
        out[f"plv_mae_{name}"] = diff[:, off].mean(-1).cpu().numpy()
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
        **plv_mae(x, y, sfreq, device),
    }
    out["amplitude_abs_diff"] = np.abs(out["amplitude_original"] - out["amplitude_reconstructed"])
    px, py = band_power(x, sfreq), band_power(y, sfreq)
    for band in px:
        out[f"band_{band}_rel_error"] = np.abs(px[band] - py[band]) / (px[band] + EPS)
    return out
