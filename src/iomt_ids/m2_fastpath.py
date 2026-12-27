"""M2 - Fast-path guard (FR2).

Constant-time checks on every packet before it is forwarded: per-source token
bucket, protocol/size schema, MQTT payload schema and vital-sign plausibility,
optional HMAC authentication, and the quarantine list set by M6. Never calls a
machine-learning model, so forwarding latency does not depend on detection.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass


class TokenBucket:
    __slots__ = ("rate", "capacity", "tokens", "last")

    def __init__(self, rate: float, capacity: float, now: float):
        self.rate, self.capacity, self.tokens, self.last = rate, capacity, capacity, now

    def allow(self, now: float) -> bool:
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


@dataclass(slots=True)
class Verdict:
    ok: bool
    reason: str = "ok"


# Decisions returned to the gateway
FORWARD = "forward"
FORWARD_ALERT = "forward_alert"      # failed a check but source is patient-critical
HOLD = "hold"


class FastPathGuard:
    def __init__(self, cfg: dict, critical_devices: set[str] | None = None, clock=time.perf_counter):
        self.rate = float(cfg["rate_limit_pps"])
        self.burst = float(cfg["burst"])
        self.allowed = {p.upper() for p in cfg["allowed_protocols"]}
        self.min_b, self.max_b = int(cfg["min_packet_bytes"]), int(cfg["max_packet_bytes"])
        self.vitals = {k: tuple(v) for k, v in cfg.get("vitals", {}).items()}
        key = cfg.get("hmac_key")
        self.hmac_key = key.encode() if isinstance(key, str) and key else None
        self.critical = set(critical_devices or ())
        self.clock = clock
        self._buckets: dict[str, TokenBucket] = {}
        self._quarantine: dict[str, float] = {}      # src -> until (clock time)

    # ---- M6 hooks ---------------------------------------------------------------------
    def restrict(self, src: str, seconds: float) -> bool:
        """Quarantine a source. Patient-critical sources are never quarantined."""
        if src in self.critical:
            return False
        self._quarantine[src] = self.clock() + seconds
        return True

    def is_quarantined(self, src: str, now: float) -> bool:
        until = self._quarantine.get(src)
        if until is None:
            return False
        if now >= until:
            del self._quarantine[src]
            return False
        return True

    # ---- checks -------------------------------------------------------------------------
    def _check_payload(self, payload: bytes) -> Verdict:
        try:
            doc = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return Verdict(False, "mqtt_schema")
        if not isinstance(doc, dict):
            return Verdict(False, "mqtt_schema")
        if self.hmac_key is not None:
            sig = doc.pop("sig", None)
            body = json.dumps(doc, sort_keys=True).encode()
            good = hmac.new(self.hmac_key, body, hashlib.sha256).hexdigest()
            if not isinstance(sig, str) or not hmac.compare_digest(sig, good):
                return Verdict(False, "auth")
        for field, (lo, hi) in self.vitals.items():
            if field in doc:
                try:
                    val = float(doc[field])
                except (TypeError, ValueError):
                    return Verdict(False, "vital_type")
                if not lo <= val <= hi:
                    return Verdict(False, "vital_implausible")
        return Verdict(True)

    def check(self, pkt, now: float | None = None) -> Verdict:
        now = self.clock() if now is None else now
        if self.is_quarantined(pkt.src, now):
            return Verdict(False, "quarantined")
        if str(pkt.proto).upper() not in self.allowed:
            return Verdict(False, "protocol")
        if not self.min_b <= int(pkt.size) <= self.max_b:
            return Verdict(False, "size")
        if pkt.payload is not None and str(pkt.proto).upper() == "MQTT":
            v = self._check_payload(pkt.payload)
            if not v.ok:
                return v
        bucket = self._buckets.get(pkt.src)
        if bucket is None:
            bucket = self._buckets[pkt.src] = TokenBucket(self.rate, self.burst, now)
        if not bucket.allow(now):
            return Verdict(False, "rate_limit")
        return Verdict(True)

    def decide(self, pkt, now: float | None = None) -> tuple[str, Verdict]:
        """FORWARD, FORWARD_ALERT (critical source failed a check) or HOLD."""
        v = self.check(pkt, now)
        if v.ok:
            return FORWARD, v
        if pkt.src in self.critical:
            return FORWARD_ALERT, v
        return HOLD, v


def sign_payload(doc: dict, key: str) -> bytes:
    """Helper for devices/tests: add an HMAC-SHA256 ``sig`` field."""
    body = json.dumps(doc, sort_keys=True).encode()
    sig = hmac.new(key.encode(), body, hashlib.sha256).hexdigest()
    return json.dumps({**doc, "sig": sig}).encode()
