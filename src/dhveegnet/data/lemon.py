"""MPI-Leipzig LEMON, preprocessed EEGLAB files (sub-XXXXXX_EC.set / _EO.set).

Observed on one sample file: 250 Hz, microvolt-range data, low-passed near 45 Hz,
VEOG already removed, bad channels removed per subject, 'boundary' annotations.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .recording import read_eeglab

# 61 scalp channels. 59 are confirmed on the sample file; T7 and TP7 are the two it
# lacked. Run `dhveegnet lemon-channels` on the full download to verify this list.
CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10",
    "AF7", "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6",
    "TP7", "CP3", "CPz", "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
NAME = re.compile(r"(sub-\d{6})_(EC|EO)\.set$", re.IGNORECASE)
YOUNG_BELOW = 45


def read_metadata(path) -> dict:
    """LEMON META csv -> {subject: {age_bin, age, age_group, sex}}."""
    out = {}
    if not path:
        return out
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        id_col = next(c for c in cols if c.strip().upper() == "ID")
        sex_col = next(c for c in cols if c.strip().lower().startswith("gender"))
        age_col = next(c for c in cols if c.strip().lower().startswith("age"))
        for row in reader:
            low_high = [int(v) for v in re.findall(r"\d+", row[age_col] or "")]
            age = sum(low_high) / len(low_high) if low_high else None
            out[row[id_col].strip()] = {
                "age_bin": (row[age_col] or "").strip(),
                "age": age,
                "age_group": None if age is None else ("young" if min(low_high) < YOUNG_BELOW else "old"),
                "sex": {"1": "F", "2": "M"}.get((row[sex_col] or "").strip()),
            }
    return out


def index(root, metadata_path=None) -> list[dict]:
    meta = read_metadata(metadata_path)
    items = []
    for path in sorted(Path(root).rglob("*.set")):
        match = NAME.search(path.name)
        if not match:
            continue
        subject, condition = match.group(1), match.group(2).upper()
        info = {"condition": condition, "class": "healthy", "age": None, "age_group": None, "sex": None}
        info.update(meta.get(subject, {}))
        items.append({"path": str(path), "subject": subject, "recording_id": f"{subject}_{condition}",
                      "meta": info})
    return items


def load(item):
    return read_eeglab(item["path"], subject=item["subject"], recording_id=item["recording_id"],
                       meta=dict(item["meta"]))


def channel_report(root) -> dict:
    """How many recordings lack each expected channel (reads headers only)."""
    import mne

    missing = {c: 0 for c in CHANNELS}
    extra: dict = {}
    counts: dict = {}
    items = index(root)
    for item in items:
        names = mne.io.read_raw_eeglab(item["path"], preload=False, verbose="error").ch_names
        low = {n.lower() for n in names}
        for c in CHANNELS:
            missing[c] += c.lower() not in low
        for n in names:
            if n.lower() not in {c.lower() for c in CHANNELS}:
                extra[n] = extra.get(n, 0) + 1
        counts[len(names)] = counts.get(len(names), 0) + 1
    complete = sum(1 for item in items if _complete(item["path"]))
    return {"recordings": len(items), "complete_recordings": complete,
            "channel_count_histogram": counts,
            "missing_per_channel": {k: v for k, v in missing.items() if v}, "unexpected_channels": extra}


def _complete(path) -> bool:
    import mne

    names = {n.lower() for n in mne.io.read_raw_eeglab(path, preload=False, verbose="error").ch_names}
    return all(c.lower() in names for c in CHANNELS)
