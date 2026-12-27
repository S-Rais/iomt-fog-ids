"""Loader for IoMT-IND2026 (IEEE DataPort, doi:10.21227/4kth-1953).

The DataPort page documents these columns: Timestamp, Device_Type, Protocol,
Packet_Size, Flow_Duration, Packet_Rate, TTL, SYN_Flag, ACK_Flag, RST_Flag,
Window_Size, Payload_Entropy, Attack_Label (Normal, DoS, MITM, Botnet).

Timestamp and Device_Type are NOT used as model inputs (label-leakage risk,
design Section II-B). The dataset is simulated (NS-3) and is never merged with the
primary dataset; it trains a separate botnet/MITM model.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..labels import map_iomtind_label

NUMERIC = ["Packet_Size", "Flow_Duration", "Packet_Rate", "TTL", "SYN_Flag",
           "ACK_Flag", "RST_Flag", "Window_Size", "Payload_Entropy"]
PROTOCOLS = ["TCP", "UDP", "MQTT", "WIFI", "OTHER"]
EXCLUDED = ["Timestamp", "Device_Type"]


def protocol_onehot(series: pd.Series) -> pd.DataFrame:
    s = series.astype(str).str.upper().str.replace(r"[^A-Z]", "", regex=True)
    s = s.where(s.isin(PROTOCOLS[:-1]), "OTHER")
    return pd.DataFrame({f"proto_{p}": (s == p).astype(float) for p in PROTOCOLS})


FEATURES = NUMERIC + [f"proto_{p}" for p in PROTOCOLS]


def load_iomtind(path: str | Path) -> pd.DataFrame:
    """Load one CSV (or every CSV in a folder) and return model-ready columns + label."""
    p = Path(path)
    files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    if not files or not files[0].exists():
        raise FileNotFoundError(f"IoMT-IND2026 CSV not found at {p}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = [c for c in NUMERIC + ["Protocol", "Attack_Label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing IoMT-IND2026 columns: {missing}")
    out = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    out = pd.concat([out, protocol_onehot(df["Protocol"])], axis=1)
    out["label"] = df["Attack_Label"].map(map_iomtind_label)
    out["subclass"] = df["Attack_Label"].astype(str)
    out["source_file"] = [f.name for f in files][0] if len(files) == 1 else "multiple"
    return out
