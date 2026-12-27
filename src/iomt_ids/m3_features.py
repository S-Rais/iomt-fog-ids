"""M3 - Feature extractor (FR3).

Returns, for a closed flow window, the raw feature row (used by the rule checks)
and the scaled vector for the ACTIVE tier only, using the preprocessor fitted on
the training split. In replay mode the window's features come from its dataset
record (CICIoMT2024 publishes window-level features); computing them from live
packets is Phase-2 work.
"""
from __future__ import annotations

import numpy as np

from .data.prep import Preprocessor


class FeatureExtractor:
    def __init__(self, preprocessor: Preprocessor, record_features: np.ndarray, columns: list[str]):
        self.pre = preprocessor
        self.records = np.asarray(record_features, dtype=float)
        self.columns = list(columns)
        self._pos = {c: i for i, c in enumerate(self.columns)}
        self._cache: dict[tuple, np.ndarray] = {}

    def _index(self, cols: tuple[str, ...]) -> np.ndarray:
        idx = self._cache.get(cols)
        if idx is None:
            missing = [c for c in cols if c not in self._pos]
            if missing:
                raise KeyError(f"Replay records lack features {missing}")
            idx = self._cache[cols] = np.array([self._pos[c] for c in cols])
        return idx

    def raw(self, record_id: int) -> np.ndarray:
        return self.records[record_id]

    def extract(self, record_id: int, features: list[str]) -> np.ndarray:
        """Scaled 1 x len(features) vector for the given tier features."""
        cols = tuple(features)
        row = self.records[record_id, self._index(cols)]
        return self.pre.transform(row, list(cols))
