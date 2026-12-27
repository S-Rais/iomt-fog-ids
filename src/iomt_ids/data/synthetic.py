"""Synthetic stand-ins for the two IEEE DataPort datasets.

!!! SYNTHETIC DATA -- FOR PIPELINE DEMONSTRATION ONLY !!!
These generators let the whole system run without the subscription-only datasets.
They write files with the SAME file names and columns as the real releases, so the
real loaders are exercised end to end. Class profiles are hand-set approximations
(rates, protocol mix, flag ratios, packet sizes) with deliberate overlap between
DoS and DDoS, so results are NOT measurements of CICIoMT2024 or IoMT-IND2026.
Every artefact trained on this data is tagged ``synthetic: true``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .ciciomt import FEATURES_44
from .iomtind import NUMERIC as IND_NUMERIC

PROTO_CODE = {"TCP": 6.0, "UDP": 17.0, "ICMP": 1.0, "ARP": 0.0}


@dataclass
class Profile:
    file: str                       # file stem as in the real release
    share: float                    # share of rows
    rate: tuple[float, float]       # lognormal (median, sigma) packets/s
    proto: dict[str, float]         # protocol mix (TCP/UDP/ICMP/ARP)
    app: dict[str, float] = field(default_factory=dict)   # HTTP/HTTPS/DNS/... share
    flags: dict[str, float] = field(default_factory=dict) # syn/ack/fin/rst/psh ratios
    size: tuple[float, float] = (120.0, 0.5)              # lognormal bytes
    ttl: float = 64.0
    number: float = 9.5


P = Profile
PROFILES: list[Profile] = [
    P("Benign", 0.16, (35, 1.0), {"TCP": .70, "UDP": .22, "ICMP": .03, "ARP": .05},
      {"HTTPS": .35, "DNS": .15, "HTTP": .05, "DHCP": .02}, {"ack": .65, "psh": .35, "syn": .03, "fin": .03},
      (260, .8), 64, 9.0),
    # ---- DDoS (many sources) ----
    P("TCP_IP-DDoS-SYN", .09, (4200, .8), {"TCP": 1}, {}, {"syn": .95, "ack": .02}, (58, .08)),
    P("TCP_IP-DDoS-TCP", .09, (4000, .8), {"TCP": 1}, {}, {"ack": .55, "psh": .3, "syn": .1}, (64, .15)),
    P("TCP_IP-DDoS-ICMP", .09, (4600, .8), {"ICMP": 1}, {}, {}, (98, .05)),
    P("TCP_IP-DDoS-UDP", .09, (4400, .8), {"UDP": 1}, {}, {}, (110, .4)),
    # ---- DoS (one source) -- deliberately overlaps DDoS ----
    P("TCP_IP-DoS-SYN", .06, (2300, .8), {"TCP": 1}, {}, {"syn": .93, "ack": .03}, (58, .08)),
    P("TCP_IP-DoS-TCP", .06, (2200, .8), {"TCP": 1}, {}, {"ack": .5, "psh": .3, "syn": .12}, (64, .15)),
    P("TCP_IP-DoS-ICMP", .06, (2500, .8), {"ICMP": 1}, {}, {}, (98, .05)),
    P("TCP_IP-DoS-UDP", .06, (2400, .8), {"UDP": 1}, {}, {}, (110, .4)),
    # ---- Recon ----
    P("Recon-Ping_Sweep", .015, (120, .9), {"ICMP": .9, "ARP": .1}, {}, {}, (74, .1), 64, 6.0),
    P("Recon-VulScan", .02, (180, 1.0), {"TCP": .95, "UDP": .05}, {"HTTP": .4, "HTTPS": .2}, {"syn": .45, "ack": .3, "rst": .2}, (90, .5)),
    P("Recon-OS_Scan", .015, (150, 1.0), {"TCP": .8, "UDP": .1, "ICMP": .1}, {}, {"syn": .5, "fin": .2, "rst": .2}, (66, .3), 64, 7.0),
    P("Recon-Port_Scan", .02, (260, 1.0), {"TCP": 1}, {}, {"syn": .75, "rst": .2}, (60, .1)),
    # ---- Spoofing ----
    P("ARP_Spoofing", .05, (28, .9), {"ARP": .55, "TCP": .35, "UDP": .1}, {"HTTPS": .1}, {"ack": .3, "psh": .1}, (90, .6), 64, 8.0),
    # ---- MQTT ----
    P("MQTT-Malformed_Data", .02, (60, 1.0), {"TCP": 1}, {}, {"psh": .55, "ack": .45, "rst": .08}, (180, .9)),
    P("MQTT-DoS-Connect_Flood", .02, (900, .8), {"TCP": 1}, {}, {"syn": .35, "ack": .45, "fin": .15}, (70, .2)),
    P("MQTT-DDoS-Connect_Flood", .025, (1400, .8), {"TCP": 1}, {}, {"syn": .35, "ack": .45, "fin": .15}, (70, .2)),
    P("MQTT-DoS-Publish_Flood", .02, (700, .8), {"TCP": 1}, {}, {"psh": .7, "ack": .6}, (150, .3)),
    P("MQTT-DDoS-Publish_Flood", .025, (1100, .8), {"TCP": 1}, {}, {"psh": .7, "ack": .6}, (150, .3)),
]


def _rows_for(profile: Profile, n: int, rng: np.random.Generator) -> pd.DataFrame:
    ln = lambda med, sig, size=n: np.exp(rng.normal(np.log(med), sig, size))  # noqa: E731
    rate = ln(*profile.rate)
    # protocol mix per window (Dirichlet around the profile)
    names = ["TCP", "UDP", "ICMP", "ARP"]
    alpha = np.array([profile.proto.get(k, 0.0) for k in names]) * 30 + 0.05
    mix = rng.dirichlet(alpha, size=n)
    df = pd.DataFrame(0.0, index=range(n), columns=FEATURES_44)
    for i, k in enumerate(names):
        df[k] = mix[:, i]
    df["Protocol Type"] = mix @ np.array([PROTO_CODE[k] for k in names]) + rng.normal(0, .3, n)
    for k in ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "DHCP"]:
        p = profile.app.get(k, 0.003)
        df[k] = np.clip(rng.beta(p * 20 + .02, (1 - p) * 20 + .02, n), 0, 1)
    df["IGMP"] = rng.binomial(1, .002, n) * rng.random(n)
    df["IPv"] = 1 - df["ARP"]
    df["LLC"] = 1 - df["ARP"] * rng.random(n) * .1
    flag_cols = {"syn": "syn_flag_number", "ack": "ack_flag_number", "fin": "fin_flag_number",
                 "rst": "rst_flag_number", "psh": "psh_flag_number"}
    for short, col in flag_cols.items():
        p = profile.flags.get(short, 0.01)
        df[col] = np.clip(rng.normal(p, .08, n), 0, 1) * df["TCP"]
    df["ece_flag_number"] = rng.binomial(1, .01, n) * df["TCP"]
    df["cwr_flag_number"] = rng.binomial(1, .01, n) * df["TCP"]
    number = np.clip(rng.normal(profile.number, 1.2, n), 1, None)
    df["Number"] = number
    for short in ["syn", "ack", "fin", "rst"]:
        df[f"{short}_count"] = df[flag_cols[short]] * number * rng.uniform(.6, 1.4, n)
    df["Rate"] = rate
    df["Srate"] = rate * rng.uniform(.9, 1.0, n)
    df["Duration"] = np.clip(rng.normal(profile.ttl, 6, n), 1, 255)
    avg = ln(*profile.size)
    std = avg * rng.uniform(.02, .6, n) * (profile.size[1] + .05)
    df["AVG"] = avg
    df["Std"] = std
    df["Min"] = np.clip(avg - 1.5 * std, 42, None)
    df["Max"] = avg + 1.5 * std
    df["Tot sum"] = avg * number
    df["Tot size"] = avg * rng.uniform(.95, 1.05, n)
    df["Header_Length"] = ln(max(rate.mean() * 2, 80), 1.2) * rng.uniform(.5, 1.5, n)
    df["IAT"] = 1.0 / np.maximum(rate, 1e-3) * 1e6 * rng.uniform(.8, 1.2, n)
    df["Magnitue"] = np.sqrt(2 * avg) * rng.uniform(.95, 1.05, n)
    df["Radius"] = np.sqrt(2) * std * rng.uniform(.8, 1.2, n)
    df["Variance"] = rng.uniform(0, 1, n) * (std > 1)
    df["Covariance"] = std ** 2 * rng.uniform(.2, 1.0, n)
    df["Weight"] = number * number * rng.uniform(.4, 1.0, n)
    return df


def make_ciciomt(out_dir: str | Path, rows: int = 60000, test_rows: int = 20000,
                 seed: int = 7, hard_case_rate: float = 0.03) -> dict:
    """Write a CICIoMT2024-shaped dataset in the official folder layout."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    total_share = sum(p.share for p in PROFILES)
    written = {}
    for split, n_total in (("train", rows), ("test", test_rows)):
        folder = out / "WiFi_and_MQTT" / "attacks" / "csv" / split
        folder.mkdir(parents=True, exist_ok=True)
        for prof in PROFILES:
            n = max(30, int(n_total * prof.share / total_share))
            df = _rows_for(prof, n, rng)
            # hard cases: a few rows drawn from a different profile (keeps their label)
            k = int(n * hard_case_rate)
            if k:
                other = PROFILES[rng.integers(len(PROFILES))]
                df.iloc[:k] = _rows_for(other, k, rng).values
            fname = f"{prof.file}_{split}.pcap.csv"
            df.to_csv(folder / fname, index=False, float_format="%.6g")
            written[f"{split}/{fname}"] = n
    meta = {"synthetic": True, "generator": "iomt_ids.data.synthetic.make_ciciomt",
            "seed": seed, "files": written,
            "note": "Synthetic stand-in for CICIoMT2024; not real measurements."}
    (out / "SYNTHETIC_README.json").write_text(json.dumps(meta, indent=2))
    return meta


IND_PROFILES = {
    # label: (rate median, size median, entropy mean, syn, ack, rst, proto mix)
    "Normal": (40, 300, 4.5, .05, .8, .02, {"MQTT": .5, "TCP": .3, "UDP": .2}),
    "DoS": (2500, 80, 2.0, .7, .2, .05, {"TCP": .7, "UDP": .3}),
    "MITM": (60, 420, 6.8, .05, .75, .12, {"TCP": .8, "MQTT": .2}),
    "Botnet": (600, 140, 5.6, .3, .5, .15, {"TCP": .5, "UDP": .3, "MQTT": .2}),
}


def make_iomtind(out_file: str | Path, rows: int = 20000, seed: int = 11) -> dict:
    """Write an IoMT-IND2026-shaped CSV (columns as documented on IEEE DataPort)."""
    rng = np.random.default_rng(seed)
    parts = []
    shares = {"Normal": .45, "DoS": .2, "MITM": .15, "Botnet": .2}
    devices = ["ECG_Monitor", "Infusion_Pump", "Wearable_Sensor", "Pulse_Oximeter", "Gateway"]
    for label, (rate, size, ent, syn, ack, rst, mix) in IND_PROFILES.items():
        n = int(rows * shares[label])
        protos = rng.choice(list(mix), size=n, p=np.array(list(mix.values())))
        parts.append(pd.DataFrame({
            "Timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 86400, n), unit="s"),
            "Device_Type": rng.choice(devices, n),
            "Protocol": protos,
            "Packet_Size": np.exp(rng.normal(np.log(size), .45, n)).round(0),
            "Flow_Duration": np.exp(rng.normal(np.log(2.0), 1.0, n)).round(4),
            "Packet_Rate": np.exp(rng.normal(np.log(rate), .9, n)).round(2),
            "TTL": rng.choice([64, 128, 255], n, p=[.6, .3, .1]) - rng.integers(0, 6, n),
            "SYN_Flag": rng.binomial(1, syn, n),
            "ACK_Flag": rng.binomial(1, ack, n),
            "RST_Flag": rng.binomial(1, rst, n),
            "Window_Size": rng.choice([1024, 8192, 29200, 64240], n),
            "Payload_Entropy": np.clip(rng.normal(ent, .9, n), 0, 8).round(3),
            "Attack_Label": label,
        }))
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    meta = {"synthetic": True, "rows": len(df), "columns": list(df.columns),
            "note": "Synthetic stand-in for IoMT-IND2026; not real measurements."}
    (out.parent / "SYNTHETIC_README.json").write_text(json.dumps(meta, indent=2))
    assert set(IND_NUMERIC) <= set(df.columns)
    return meta
