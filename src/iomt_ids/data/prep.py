"""Cleaning, leakage-safe splitting, preprocessing and resampling (design Section II-D)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

META_COLUMNS = ["label", "subclass", "source_file"]


def clean(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict]:
    """Drop duplicates and rows with missing/infinite feature values."""
    before = len(df)
    df = df.copy()
    df[features] = df[features].apply(pd.to_numeric, errors="coerce")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    na_rows = int(df[features].isna().any(axis=1).sum())
    df = df.dropna(subset=features)
    dup_rows = int(df.duplicated(subset=features + ["label"]).sum())
    df = df.drop_duplicates(subset=features + ["label"]).reset_index(drop=True)
    report = {"rows_in": before, "rows_nan_inf_dropped": na_rows,
              "rows_duplicate_dropped": dup_rows, "rows_out": len(df)}
    log.info("clean: %s", report)
    return df, report


def split(df: pd.DataFrame, seed: int = 42, val: float = 0.15, test: float = 0.15):
    """Stratified 70/15/15 split, done BEFORE any scaling or resampling."""
    strat = df["label"]
    train_val, test_df = train_test_split(df, test_size=test, stratify=strat, random_state=seed)
    rel_val = val / (1.0 - test)
    train_df, val_df = train_test_split(train_val, test_size=rel_val,
                                        stratify=train_val["label"], random_state=seed)
    return (train_df.reset_index(drop=True), val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


class Preprocessor:
    """Per-column clip-and-scale fitted on the TRAINING split only.

    Implemented in NumPy so a single flow window can be transformed in a few
    microseconds on the gateway, and any subset of columns can be transformed
    (each tier uses its own feature list).
    """

    def __init__(self, low_q: float = 0.001, high_q: float = 0.999):
        self.low_q, self.high_q = low_q, high_q
        self.columns: list[str] = []
        self.lo = self.hi = self.mean = self.std = None

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.columns = list(X.columns)
        arr = X.to_numpy(dtype=float)
        self.lo = np.quantile(arr, self.low_q, axis=0)
        self.hi = np.quantile(arr, self.high_q, axis=0)
        clipped = np.clip(arr, self.lo, self.hi)
        self.mean = clipped.mean(axis=0)
        std = clipped.std(axis=0)
        self.std = np.where(std < 1e-12, 1.0, std)
        return self

    def _idx(self, cols: list[str]) -> np.ndarray:
        pos = {c: i for i, c in enumerate(self.columns)}
        missing = [c for c in cols if c not in pos]
        if missing:
            raise KeyError(f"Preprocessor was not fitted on columns: {missing}")
        return np.array([pos[c] for c in cols])

    def transform(self, X, cols: list[str] | None = None) -> np.ndarray:
        cols = cols or self.columns
        idx = self._idx(cols)
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return (np.clip(arr, self.lo[idx], self.hi[idx]) - self.mean[idx]) / self.std[idx]


def resample_train(X: np.ndarray, y: np.ndarray, seed: int = 42, target_ratio: float = 0.25):
    """SMOTE on the training split only, lifting each minority class to
    ``target_ratio`` x the majority class. Falls back to no resampling when
    imbalanced-learn is not installed (class weights are used instead)."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:  # pragma: no cover - optional dependency
        log.warning("imbalanced-learn not installed: skipping SMOTE")
        return X, y, {"smote": False}
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max() * target_ratio)
    strategy = {c: target for c, n in zip(classes, counts) if n < target}
    if not strategy:
        return X, y, {"smote": False, "reason": "already balanced"}
    k = max(1, min(5, int(counts.min()) - 1))
    sm = SMOTE(sampling_strategy=strategy, random_state=seed, k_neighbors=k)
    Xr, yr = sm.fit_resample(X, y)
    return Xr, yr, {"smote": True, "added_rows": int(len(yr) - len(y)),
                    "per_class_after": {str(c): int(n) for c, n in zip(*np.unique(yr, return_counts=True))}}
