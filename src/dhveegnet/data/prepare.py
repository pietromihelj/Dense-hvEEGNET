"""Raw recordings -> cache of segments.

Cache folder: ``segments.f32`` (N, C, T) raw float32 in microvolts, ``segments.csv``
(one row per segment) and ``info.json`` (channels, preprocessing, split, rejections).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import write_json
from . import blocks, lemon, synthetic, tuab
from .split import split_subjects


def _source(cfg_data):
    name = cfg_data["dataset"]
    if name == "synthetic":
        return synthetic.index(cfg_data), synthetic.load, synthetic.channel_names(cfg_data["synthetic"]["n_channels"])
    if not cfg_data["root"]:
        raise ValueError(f"data.root is required for dataset {name}")
    if name == "lemon":
        return lemon.index(cfg_data["root"], cfg_data["metadata"]), lemon.load, lemon.CHANNELS
    return tuab.index(cfg_data["root"]), tuab.load, tuab.CHANNELS


def _filter_items(items, cfg_data):
    for key, field in (("conditions", "condition"), ("age_groups", "age_group"), ("classes", "class")):
        wanted = cfg_data[key]
        if wanted:
            items = [i for i in items if i["meta"].get(field) in wanted]
    cap = cfg_data["max_recordings"]
    return _balanced(items, cap, cfg_data["split_seed"]) if cap and cap < len(items) else items


def _balanced(items, cap, seed):
    """``cap`` recordings drawn at random, taking one class after the other."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for item in items:
        groups.setdefault(str(item["meta"].get("class")), []).append(item)
    queues = [[g[i] for i in rng.permutation(len(g))] for _, g in sorted(groups.items())]
    picked = []
    while len(picked) < cap:
        for queue in queues:
            if queue and len(picked) < cap:
                picked.append(queue.pop())
    return sorted(picked, key=lambda i: i["path"])


def prepare(cfg: dict) -> dict:
    d = cfg["data"]
    items, load, default_channels = _source(d)
    items = _filter_items(items, d)
    if not items:
        raise RuntimeError("No recordings found: check data.root and the filters")
    channels = list(d["channels"] or default_channels)
    if d["missing_channels"] == "common_subset":
        for item in items:
            have = {n.lower() for n in load(item).ch_names}
            channels = [c for c in channels if c.lower() in have]
        if not channels:
            raise RuntimeError("No channel is shared by all recordings")

    out = Path(d["cache"])
    out.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(d["segment_seconds"] * d["sfreq"]))
    rows, rejected, dropped = [], Counter(), []
    with open(out / "segments.f32", "wb") as fh:
        for item in items:
            rec = load(item)
            rec = blocks.select_channels(rec, channels, d["missing_channels"])
            if rec is None:
                dropped.append({"recording_id": item["recording_id"], "reason": "missing_channels"})
                continue
            rec = blocks.resample(rec, d["sfreq"])
            rec = blocks.filter_recording(rec, d["bandpass"], d["notch"])
            for start, seg in blocks.segment(rec, n_samples):
                reason = blocks.quality_issue(seg, rec.mask, d["qc"])
                if reason:
                    rejected[(rec.subject, str(rec.meta.get("class")), reason)] += 1
                    continue
                np.ascontiguousarray(seg, dtype="<f4").tofile(fh)
                rows.append({"segment": len(rows), "subject": rec.subject, "recording_id": rec.recording_id,
                             "start_sample": start, **rec.meta,
                             "missing_channels": int((rec.mask == 0).sum())})
    if not rows:
        if len(dropped) == len(items):
            raise RuntimeError(f"All {len(items)} recordings lack some of the requested channels "
                               "(data.missing_channels=drop_recording); see `dhveegnet lemon-channels`")
        raise RuntimeError("Every segment was rejected; see the QC thresholds")

    table = pd.DataFrame(rows)
    subjects = table.drop_duplicates("subject").set_index("subject")
    strata = {s: "|".join(str(r.get(k)) for k in ("class", "age_group", "sex")) for s, r in subjects.iterrows()}
    assignment = split_subjects(strata, d["split"], d["split_seed"])
    table["split"] = table["subject"].map(assignment)
    table.to_csv(out / "segments.csv", index=False)

    info = {
        "n_segments": len(table), "n_channels": len(channels), "n_samples": n_samples, "channels": channels,
        "sfreq": d["sfreq"], "units": "uV", "reference": "as distributed by the dataset (not re-referenced)",
        "dataset": d["dataset"], "preprocessing": d,
        "subjects_per_split": table.drop_duplicates("subject")["split"].value_counts().to_dict(),
        "segments_per_split": table["split"].value_counts().to_dict(),
        "dropped_recordings": dropped,
        "rejected_segments": [{"subject": s, "class": c, "reason": r, "count": n}
                              for (s, c, r), n in sorted(rejected.items())],
        "scaling": _scaling_stats(out, table, len(channels), n_samples, d["scaling"]),
    }
    write_json(out / "info.json", info)
    return info


def _scaling_stats(out, table, n_channels, n_samples, mode):
    """Mean and std computed on the training split only."""
    if mode == "none":
        return {"mode": "none"}
    data = np.memmap(out / "segments.f32", "<f4", "r", shape=(len(table), n_channels, n_samples))
    total, square, count = np.zeros(n_channels), np.zeros(n_channels), 0
    for i in table.index[table["split"] == "train"]:
        x = np.asarray(data[i], np.float64)
        total += x.sum(axis=1)
        square += (x ** 2).sum(axis=1)
        count += n_samples
    if mode == "global":
        total = np.full(n_channels, total.mean())
        square = np.full(n_channels, square.mean())
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean ** 2, 1e-12))
    return {"mode": mode, "mean": mean.tolist(), "std": std.tolist()}
