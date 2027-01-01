"""TUH Abnormal EEG Corpus (TUAB), EDF files.

Documented layout (not yet verified on real files):
``.../{train,eval}/{normal,abnormal}/01_tcp_ar/<subject>_s001_t000.edf`` with
channel names such as ``EEG FP1-REF`` or ``EEG FP1-LE``. US mains: notch at 60 Hz.
"""
from __future__ import annotations

import re
from pathlib import Path

from .recording import read_edf

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4",
            "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
_CASE = {c.upper(): c for c in CHANNELS + ["A1", "A2", "T1", "T2"]}
_NAME = re.compile(r"^(?:EEG )?([A-Z0-9]+)(?:-(?:REF|LE))?$")


def clean_name(name: str) -> str:
    match = _NAME.match(name.strip().upper())
    return _CASE.get(match.group(1), name) if match else name


def index(root) -> list[dict]:
    items = []
    for path in sorted(Path(root).rglob("*.edf")):
        parts = [p.lower() for p in path.parts]
        label = "abnormal" if "abnormal" in parts else "normal" if "normal" in parts else "unknown"
        subject = path.stem.split("_")[0]
        items.append({"path": str(path), "subject": subject, "recording_id": path.stem,
                      "meta": {"class": label, "condition": None, "age": None, "age_group": None, "sex": None,
                               "official_split": "eval" if "eval" in parts else "train"}})
    return items


def load(item):
    rec = read_edf(item["path"], subject=item["subject"], recording_id=item["recording_id"],
                   meta=dict(item["meta"]))
    rec.ch_names = [clean_name(n) for n in rec.ch_names]
    return rec
