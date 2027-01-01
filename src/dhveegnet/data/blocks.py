"""Preprocessing blocks. Every block works on one recording and uses no cross-recording statistics."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .recording import Recording


def select_channels(rec: Recording, channels: list, policy: str) -> Recording | None:
    """Reorder to ``channels``. Returns None if the recording must be discarded."""
    lookup = {n.lower(): i for i, n in enumerate(rec.ch_names)}
    missing = [c for c in channels if c.lower() not in lookup]
    if missing and policy in ("drop_recording", "common_subset"):
        # common_subset: `channels` has already been reduced to the shared set by prepare.
        return None
    data = np.zeros((len(channels), rec.data.shape[1]), np.float32)
    mask = np.ones(len(channels), np.float32)
    for row, name in enumerate(channels):
        if name.lower() in lookup:
            data[row] = rec.data[lookup[name.lower()]]
        else:
            mask[row] = 0.0
    if missing and policy == "interpolate":
        data = _interpolate(data, mask, channels, rec.sfreq)
    return Recording(data=data, sfreq=rec.sfreq, ch_names=list(channels), subject=rec.subject,
                     recording_id=rec.recording_id, meta=dict(rec.meta), boundaries=list(rec.boundaries), mask=mask)


def _interpolate(data, mask, channels, sfreq):
    """Spherical spline interpolation (MNE, standard 10-05 positions)."""
    import mne

    info = mne.create_info(list(channels), sfreq, "eeg")
    info.set_montage("standard_1005", match_case=False)
    raw = mne.io.RawArray(data * 1e-6, info, verbose="error")
    raw.info["bads"] = [c for c, m in zip(channels, mask) if m == 0]
    raw.interpolate_bads(verbose="error")
    return (raw.get_data() * 1e6).astype(np.float32)


def contiguous_pieces(n_samples: int, boundaries: list) -> list:
    cuts = [0] + [b for b in sorted(set(boundaries)) if 0 < b < n_samples] + [n_samples]
    return list(zip(cuts[:-1], cuts[1:]))


def filter_recording(rec: Recording, bandpass, notch) -> Recording:
    """Zero-phase band-pass and notch, applied separately to each contiguous piece."""
    nyquist = rec.sfreq / 2
    sos_list = []
    if bandpass:
        low, high = bandpass
        if low and high and high < nyquist:
            sos_list.append(signal.butter(4, [low, high], "bandpass", fs=rec.sfreq, output="sos"))
        elif low:
            sos_list.append(signal.butter(4, low, "highpass", fs=rec.sfreq, output="sos"))
    if notch and notch < nyquist:
        b, a = signal.iirnotch(notch, 30.0, fs=rec.sfreq)
        sos_list.append(signal.tf2sos(b, a))
    out = rec.data.astype(np.float64)
    for start, stop in contiguous_pieces(out.shape[1], rec.boundaries):
        for sos in sos_list:
            if stop - start > 3 * (2 * len(sos) + 1):
                out[:, start:stop] = signal.sosfiltfilt(sos, out[:, start:stop], axis=1)
    rec.data = out.astype(np.float32)
    return rec


def resample(rec: Recording, sfreq: float) -> Recording:
    if abs(rec.sfreq - sfreq) < 1e-6:
        return rec
    from fractions import Fraction

    ratio = Fraction(sfreq / rec.sfreq).limit_denominator(1000)
    rec.data = signal.resample_poly(rec.data, ratio.numerator, ratio.denominator, axis=1).astype(np.float32)
    rec.boundaries = [int(round(b * sfreq / rec.sfreq)) for b in rec.boundaries]
    rec.sfreq = sfreq
    return rec


def segment(rec: Recording, n_samples: int):
    """Non-overlapping windows that never cross a discontinuity. Yields (start, array)."""
    for start, stop in contiguous_pieces(rec.data.shape[1], rec.boundaries):
        for s in range(start, stop - n_samples + 1, n_samples):
            yield s, rec.data[:, s:s + n_samples]


def quality_issue(seg: np.ndarray, mask: np.ndarray | None, qc: dict) -> str | None:
    """Reason for rejecting one segment, or None. Zero-filled channels are ignored."""
    if mask is not None:
        seg = seg[mask > 0]
    if not np.isfinite(seg).all():
        return "nan_or_inf"
    if (seg.std(axis=1) < qc["flat_std_uv"]).any():
        return "flat_channel"
    peak = np.abs(seg).max(axis=1, keepdims=True)
    if (peak > qc["max_abs_uv"]).any():
        return "extreme_amplitude"
    # Saturation: many samples stuck at the channel's own extreme value.
    if ((np.abs(seg) >= peak).mean(axis=1) > qc["max_saturated_fraction"]).any():
        return "saturated"
    return None
