"""Unified gateway threat model (design Table III).

Every dataset's native label is mapped to these gateway classes. A class that a
dataset does not contain is never invented for it.
"""
from __future__ import annotations

import re

BENIGN = "BENIGN"

# Primary dataset: CIC_IoMT_2024_WiFi_MQTT (CICIoMT2024, Wi-Fi + MQTT part)
PRIMARY_CLASSES = ["BENIGN", "DOS", "DDOS", "SPOOFING", "RECON", "MQTT"]

# Secondary dataset: IoMT-IND2026 (native Botnet and MITM labels)
SECONDARY_CLASSES = ["BENIGN", "DOS", "MITM", "BOTNET"]

# Label used by rule-based checks (MINIMAL / FAILSAFE) when no class model ran
UNKNOWN_ATTACK = "UNKNOWN_ATTACK"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def label_from_filename(name: str) -> tuple[str, str]:
    """Map a CICIoMT2024 CSV file name to (gateway class, sub-class).

    Real files look like ``TCP_IP-DDoS-SYN1_train.pcap.csv``,
    ``MQTT-DoS-Publish_Flood_train.pcap.csv``, ``Recon-Port_Scan_test.pcap.csv``,
    ``ARP_Spoofing_train.pcap.csv`` and ``Benign_train.pcap.csv``.

    Order matters: MQTT floods contain "DoS"/"DDoS" in their names but belong to
    the MQTT class, and "DDoS" contains "DoS".
    """
    stem = name.split("/")[-1]
    stem = re.sub(r"\.pcap\.csv$|\.csv$", "", stem, flags=re.I)
    stem = re.sub(r"[_-](train|test)$", "", stem, flags=re.I)
    sub = re.sub(r"\d+$", "", stem)
    n = _norm(stem)
    if "mqtt" in n:
        cls = "MQTT"
    elif "ddos" in n:
        cls = "DDOS"
    elif re.search(r"(^|-)dos(-|$)", n):
        cls = "DOS"
    elif "recon" in n or "scan" in n or "sweep" in n:
        cls = "RECON"
    elif "spoof" in n or "arp" in n:
        cls = "SPOOFING"
    elif "benign" in n or "normal" in n:
        cls = BENIGN
    else:
        raise ValueError(f"Cannot map file name to a gateway class: {name!r}")
    return cls, sub


def map_iomtind_label(value: str) -> str:
    """Map an IoMT-IND2026 ``Attack_Label`` value to a gateway class."""
    n = _norm(str(value))
    table = {"normal": BENIGN, "benign": BENIGN, "dos": "DOS", "mitm": "MITM",
             "man-in-the-middle": "MITM", "botnet": "BOTNET", "bot": "BOTNET"}
    if n not in table:
        raise ValueError(f"Unknown IoMT-IND2026 label: {value!r}")
    return table[n]


def is_attack(label: str) -> bool:
    return label != BENIGN
