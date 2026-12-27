"""Configuration loading with validated defaults."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "gateway": {"latency_budget_ms": 100, "window_packets": 10, "slow_queue_max": 5000},
    "fast_path": {
        "rate_limit_pps": 300, "burst": 600,
        "allowed_protocols": ["TCP", "UDP", "MQTT", "ICMP", "ARP", "HTTP", "HTTPS",
                              "DNS", "DHCP", "IGMP", "OTHER"],
        "min_packet_bytes": 20, "max_packet_bytes": 1600,
        "vitals": {"heart_rate": [25, 250], "spo2": [50, 100], "temp_c": [30, 43]},
        "hmac_key": None,
    },
    "monitor": {"interval_s": 1.0, "theta_hi": 80, "theta_lo": 60, "r_min": 15,
                "r_ok": 30, "dwell_s": 5, "p95_window": 200},
    "response": {"tau": 0.5, "K": 3, "alpha": 0.5, "restrict_seconds": 30,
                 "critical_devices": ["ecg-01", "ecg-02", "infusion-01", "infusion-02", "spo2-01"]},
    "explainer": {"enabled": True, "top_k": 5, "max_per_second": 5},
    "detector": {"models_dir": "models", "attack_threshold": 0.5},
    "tiers": {
        "FULL": {"max_p95_ms": 20.0, "max_size_kb": 20000},
        "REDUCED": {"max_p95_ms": 5.0, "max_size_kb": 3000},
        "MINIMAL": {"max_p95_ms": 1.0, "max_size_kb": 200},
    },
}


class ConfigError(ValueError):
    """Raised when a configuration value is missing or out of range."""


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def validate(cfg: dict) -> dict:
    m = cfg["monitor"]
    if not 0 < m["theta_lo"] < m["theta_hi"] <= 100:
        raise ConfigError("monitor: need 0 < theta_lo < theta_hi <= 100 (hysteresis band)")
    if not 0 <= m["r_min"] < m["r_ok"] <= 100:
        raise ConfigError("monitor: need 0 <= r_min < r_ok <= 100")
    if m["dwell_s"] < 0 or m["interval_s"] <= 0:
        raise ConfigError("monitor: dwell_s must be >= 0 and interval_s > 0")
    r = cfg["response"]
    if not 0 < r["alpha"] <= 1:
        raise ConfigError("response.alpha must be in (0, 1]")
    if int(r["K"]) < 1:
        raise ConfigError("response.K must be >= 1")
    if not 0 < r["tau"] < 1:
        raise ConfigError("response.tau must be in (0, 1)")
    g = cfg["gateway"]
    if g["latency_budget_ms"] <= 0 or g["window_packets"] < 1:
        raise ConfigError("gateway: latency_budget_ms > 0 and window_packets >= 1 required")
    f = cfg["fast_path"]
    if f["rate_limit_pps"] <= 0 or f["burst"] <= 0:
        raise ConfigError("fast_path: rate_limit_pps and burst must be > 0")
    return cfg


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load YAML config (or defaults), apply overrides and validate."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        with p.open() as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return validate(cfg)
