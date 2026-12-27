"""M6 - Response and alert manager (FR6; design Fig. 9, Algorithm 2).

    e[v] <- alpha * score + (1 - alpha) * e[v]          (EWMA per source)
    c[v] <- c[v] + 1 if e[v] >= tau else 0
    c[v] <  K                     -> watch (logged)
    sustained, patient-critical   -> alert clinician, keep forwarding (never blocked)
    sustained, not critical       -> restrict source in M2 + alert analyst
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import asdict, dataclass, field

from .labels import BENIGN

_ids = itertools.count(1)


@dataclass
class Alert:
    alert_id: int
    t: float
    src: str
    attack_class: str
    confidence: float
    tier: str
    path: str
    patient_critical: bool
    action: str                     # "restricted" | "alert_only" | "already_restricted"
    windows_sustained: int
    true_label: str = ""
    top_features: list = field(default_factory=list)
    explanation_ms: float | None = None

    def to_dict(self):
        return asdict(self)


class ResponseManager:
    def __init__(self, cfg: dict, restrict_fn=None, notify_fn=None, clock=time.perf_counter):
        self.tau, self.K, self.alpha = float(cfg["tau"]), int(cfg["K"]), float(cfg["alpha"])
        self.restrict_seconds = float(cfg["restrict_seconds"])
        self.critical = set(cfg.get("critical_devices", []))
        self.restrict_fn = restrict_fn or (lambda src, secs: True)
        self.notify_fn = notify_fn or (lambda alert: None)
        self.clock = clock
        self.ewma: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self.alerts: list[Alert] = []
        self.watch_events = 0
        self._restricted_until: dict[str, float] = {}
        self._alert_cooldown_until: dict[str, float] = {}
        self.suppressed_repeats = 0
        self._lock = threading.Lock()

    def evaluate(self, det) -> Alert | None:
        src = det.src
        score = float(det.score) if det.pred_label != BENIGN else min(float(det.score), self.tau * 0.99)
        with self._lock:
            # BUG-07: seeding the EWMA at 0 wasted the first window (0.5 x 0.9 = 0.45 < tau),
            # so action came after K + 1 windows, not K. Seed with the first observation.
            prev = self.ewma.get(src)
            e = score if prev is None else self.alpha * score + (1 - self.alpha) * prev
            self.ewma[src] = e
            c = self.count.get(src, 0) + 1 if e >= self.tau else 0
            self.count[src] = c
            if c < self.K:
                if e >= self.tau:
                    self.watch_events += 1
                return None
            now = self.clock()
            critical = src in self.critical
            if critical:
                # BUG-05: a critical source is never restricted, so without a cooldown it
                # re-alerted every K windows. One alert per cooldown period per source.
                if self._alert_cooldown_until.get(src, 0) > now:
                    self.count[src] = 0
                    self.suppressed_repeats += 1
                    return None
                self._alert_cooldown_until[src] = now + self.restrict_seconds
                action = "alert_only"
            elif self._restricted_until.get(src, 0) > now:
                return None          # already restricted: no duplicate alert storm
            else:
                ok = self.restrict_fn(src, self.restrict_seconds)
                action = "restricted" if ok else "alert_only"
                if ok:
                    self._restricted_until[src] = now + self.restrict_seconds
            self.count[src] = 0      # start a fresh run of evidence after acting
            attack = det.pred_label if det.pred_label != BENIGN else "UNKNOWN_ATTACK"
            alert = Alert(next(_ids), now, src, attack, round(e, 4), det.tier, det.path,
                          critical, action, c, det.true_label)
            self.alerts.append(alert)
        self.notify_fn(alert)
        return alert
