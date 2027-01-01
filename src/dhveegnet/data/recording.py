"""A recording in memory and the readers for EEGLAB (.set) and EDF files."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recording:
    data: np.ndarray                 # (channels, samples), microvolts
    sfreq: float
    ch_names: list
    subject: str
    recording_id: str
    meta: dict = field(default_factory=dict)   # condition, age_group, sex, class, ...
    boundaries: list = field(default_factory=list)  # sample indices where the signal is discontinuous
    mask: np.ndarray | None = None   # 1 = real channel, 0 = filled with zeros


def _from_mne(raw, **kwargs) -> Recording:
    data = (raw.get_data() * 1e6).astype(np.float32)
    sfreq = float(raw.info["sfreq"])
    bounds = sorted(
        int(round(onset * sfreq)) for onset, desc in zip(raw.annotations.onset, raw.annotations.description)
        if str(desc).lower() == "boundary"
    )
    return Recording(data=data, sfreq=sfreq, ch_names=list(raw.ch_names), boundaries=bounds, **kwargs)


def read_eeglab(path, **kwargs) -> Recording:
    import mne

    return _from_mne(mne.io.read_raw_eeglab(path, preload=True, verbose="error"), **kwargs)


def read_edf(path, **kwargs) -> Recording:
    import mne

    return _from_mne(mne.io.read_raw_edf(path, preload=True, verbose="error"), **kwargs)
