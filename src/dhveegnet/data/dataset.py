from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..utils import read_json


class Segments(torch.utils.data.Dataset):
    """One split of a prepared cache. Items are (1, C, T) tensors in model units."""

    def __init__(self, cache, split: str, max_segments: int | None = None, classes: list | None = None):
        self.cache = Path(cache)
        self.info = read_json(self.cache / "info.json")
        table = pd.read_csv(self.cache / "segments.csv")
        table = table[table["split"] == split]
        if classes:                     # one cache, classes chosen when reading it
            table = table[table["class"].isin(classes)]
        self.table = table.reset_index(drop=True)
        if max_segments and len(self.table) > max_segments:
            keep = np.linspace(0, len(self.table) - 1, max_segments).astype(int)
            self.table = self.table.iloc[keep].reset_index(drop=True)
        if not len(self.table):
            raise RuntimeError(f"Split '{split}' of {cache} is empty")
        self.shape = (self.info["n_segments"], self.info["n_channels"], self.info["n_samples"])
        scaling = self.info["scaling"]
        c = self.info["n_channels"]
        self.mean = np.asarray(scaling.get("mean", np.zeros(c)), np.float32)[:, None]
        self.std = np.asarray(scaling.get("std", np.ones(c)), np.float32)[:, None]
        self._data = None  # opened lazily so that DataLoader workers each map the file

    def __getstate__(self):
        return {**self.__dict__, "_data": None}

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        if self._data is None:
            self._data = np.memmap(self.cache / "segments.f32", "<f4", "r", shape=self.shape)
        x = (np.array(self._data[self.table["segment"].iat[i]]) - self.mean) / self.std
        return torch.from_numpy(x)[None]

    def to_microvolts(self, x: np.ndarray) -> np.ndarray:
        """(N, C, T) in model units -> microvolts."""
        return x * self.std + self.mean


def loader(dataset, batch_size, shuffle=False, num_workers=0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       pin_memory=torch.cuda.is_available(), generator=generator,
                                       persistent_workers=num_workers > 0)
