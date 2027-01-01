"""Subject-level stratified split: a subject never appears in two sets."""
from __future__ import annotations

import numpy as np

NAMES = ("train", "val", "test")


def split_subjects(strata: dict, fractions, seed: int) -> dict:
    """``strata`` maps subject -> stratum label. Returns subject -> train/val/test.

    Each stratum is shuffled, strata are concatenated, and sets are filled by
    keeping every set as close as possible to its target share at every step, so
    that small strata are spread too.
    """
    rng = np.random.default_rng(seed)
    ordered = []
    for label in sorted(set(strata.values())):
        members = sorted(s for s, v in strata.items() if v == label)
        ordered.extend(members[i] for i in rng.permutation(len(members)))
    counts = np.zeros(3)
    out = {}
    for n, subject in enumerate(ordered, 1):
        deficit = np.asarray(fractions) * n - counts
        k = int(np.argmax(deficit))
        counts[k] += 1
        out[subject] = NAMES[k]
    return out
