"""Loader for CICIoMT2024 / CIC_IoMT_2024_WiFi_MQTT feature CSVs.

Download (IEEE DataPort, subscription): doi:10.21227/tq0p-ag21, or the CIC release.
Place the CSVs anywhere under ``data/ciciomt2024/`` -- e.g. the official layout
``WiFi_and_MQTT/attacks/csv/train/*.csv`` and ``.../csv/test/*.csv``. Each file holds
one attack (or benign) and its name gives the label.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..labels import label_from_filename

# The 44 window-level features published for CICIoMT2024 (spelling as released,
# including "Magnitue").
FEATURES_44 = [
    "Header_Length", "Protocol Type", "Duration", "Rate", "Srate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP",
    "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number",
    "Magnitue", "Radius", "Covariance", "Variance", "Weight",
]

LABEL_COLUMNS = ("label", "Label", "class", "Class")


def _key(col: str) -> str:
    return re.sub(r"[^a-z0-9]", "", col.lower())


_CANON = {_key(c): c for c in FEATURES_44}
# alternative spellings seen in the CIC releases
_CANON[_key("Header-Length")] = "Header_Length"
_CANON[_key("Magnitude")] = "Magnitue"


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to the canonical 44 names; unknown columns are kept."""
    rename = {c: _CANON[_key(c)] for c in df.columns if _key(c) in _CANON}
    return df.rename(columns=rename)


def find_csvs(root: str | Path, split: str | None = None) -> list[Path]:
    """All CSV files under ``root``; with ``split`` only those whose path says train/test."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    files = sorted(p for p in root.rglob("*.csv") if "profiling" not in str(p).lower())
    if split:
        files = [p for p in files if re.search(rf"(^|[\\/_.-]){split}([\\/_.-]|$)", str(p), re.I)]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root} (split={split})")
    return files


def load_ciciomt(root: str | Path, split: str | None = None,
                 max_rows_per_file: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Load every CSV, attach ``label`` (gateway class), ``subclass`` and ``source_file``.

    ``max_rows_per_file`` samples rows per file so the very large release fits in RAM.
    """
    frames = []
    rng = np.random.default_rng(seed)
    for path in find_csvs(root, split):
        df = normalise_columns(pd.read_csv(path, low_memory=False))
        if max_rows_per_file and len(df) > max_rows_per_file:
            idx = rng.choice(len(df), size=max_rows_per_file, replace=False)
            df = df.iloc[np.sort(idx)]
        label_col = next((c for c in LABEL_COLUMNS if c in df.columns), None)
        if label_col is not None:
            # a per-row label column wins over the file name
            from ..labels import PRIMARY_CLASSES
            df["label"] = df.pop(label_col).astype(str).str.upper()
            bad = set(df["label"]) - set(PRIMARY_CLASSES)
            if bad:
                raise ValueError(f"{path.name}: labels {sorted(bad)} are not gateway classes")
            df["subclass"] = df["label"]
        else:
            cls, sub = label_from_filename(path.name)
            df["label"] = cls
            df["subclass"] = sub
        df["source_file"] = path.name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    missing = [c for c in FEATURES_44 if c not in out.columns]
    if missing:
        raise ValueError(f"Missing CICIoMT2024 feature columns: {missing}")
    return out
