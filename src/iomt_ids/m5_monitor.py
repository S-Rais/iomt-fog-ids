"""M5 - Resource monitor and tier selector (FR5, FR8; design Fig. 3, Fig. 8, Algorithm 1).

Every interval it samples CPU %, free RAM % and the p95 detection latency, and:
  * latency over budget or detector unhealthy -> FAILSAFE
  * FAILSAFE -> MINIMAL once latency is back in budget and the detector is healthy
  * CPU > theta_hi (or RAM < r_min) held for dwell  -> one tier DOWN
  * CPU < theta_lo and RAM > r_ok held for dwell     -> one tier UP
  * otherwise keep the tier (hysteresis band)
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

from .m4_detector import FAILSAFE, TIERS


def effective_cpus() -> float:
    """CPUs actually available: cgroup v2 quota (containers), affinity, or count."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(float(quota) / float(period), 0.1)
    except (OSError, ValueError):
        pass
    try:
        return float(len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - non-Linux
        return float(psutil.cpu_count() or 1)


def memory_limit_bytes() -> float:
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw != "max":
            return float(raw)
    except OSError:
        pass
    return float(psutil.virtual_memory().total)


@dataclass
class Snapshot:
    t: float
    cpu: float          # % of effective CPUs used by this process
    ram_free: float     # % of memory limit still free
    p95_ms: float
    queue: int


class ProcessSampler:
    """CPU % of this process normalised by effective CPUs; RAM % free of the limit."""

    def __init__(self):
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        self.cpus = effective_cpus()
        self.mem_limit = memory_limit_bytes()

    def __call__(self) -> tuple[float, float]:
        cpu = self.proc.cpu_percent(None) / self.cpus
        if self.mem_limit < psutil.virtual_memory().total:
            free = 100.0 * (1 - self.proc.memory_info().rss / self.mem_limit)
        else:
            free = psutil.virtual_memory().available * 100.0 / psutil.virtual_memory().total
        return min(cpu, 100.0), max(free, 0.0)


class LatencyTracker:
    """Thread-safe rolling window of detection lags (ms)."""

    def __init__(self, size: int = 200):
        self._buf: deque[float] = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, ms: float) -> None:
        with self._lock:
            self._buf.append(ms)

    def p95(self) -> float:
        with self._lock:
            return float(np.percentile(self._buf, 95)) if self._buf else 0.0

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


def down(tier: str) -> str:
    return TIERS[min(TIERS.index(tier) + 1, len(TIERS) - 1)]


def up(tier: str) -> str:
    return TIERS[max(TIERS.index(tier) - 1, 0)]


class ResourceMonitor:
    def __init__(self, cfg: dict, budget_ms: float, latency: LatencyTracker,
                 sampler=None, is_healthy=lambda: True, queue_depth=lambda: 0,
                 clock=time.monotonic, start_tier: str = "FULL", adaptive: bool = True):
        self.cfg, self.budget_ms, self.latency = cfg, budget_ms, latency
        self.sampler = sampler or ProcessSampler()
        self.is_healthy, self.queue_depth, self.clock = is_healthy, queue_depth, clock
        self.adaptive = adaptive
        self.tier = start_tier
        self._hi_since: float | None = None
        self._lo_since: float | None = None
        self._lock = threading.Lock()
        self.switches: list[dict] = []
        self.samples: list[Snapshot] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def current(self) -> str:
        with self._lock:
            return self.tier

    def _set(self, new: str, reason: str, snap: Snapshot) -> None:
        if new != self.tier:
            self.switches.append({"t": snap.t, "from": self.tier, "to": new, "reason": reason,
                                  "cpu": round(snap.cpu, 1), "p95_ms": round(snap.p95_ms, 2)})
            self.tier = new
            self._hi_since = self._lo_since = None
            if new == "MINIMAL" and reason.startswith("recovered"):
                self.latency.clear()   # judge the new state on fresh latencies

    def tick(self) -> tuple[str, str]:
        """One iteration of Algorithm 1. Returns (tier, reason)."""
        now = self.clock()
        cpu, ram = self.sampler()
        snap = Snapshot(now, cpu, ram, self.latency.p95(), self.queue_depth())
        self.samples.append(snap)
        if not self.adaptive:
            return self.tier, "fixed tier (baseline)"
        m = self.cfg
        with self._lock:
            healthy = self.is_healthy()
            if snap.p95_ms > self.budget_ms or not healthy:
                reason = "detector unhealthy" if not healthy else f"p95 {snap.p95_ms:.1f} ms > budget"
                self._set(FAILSAFE, reason, snap)
                return self.tier, reason
            if self.tier == FAILSAFE:
                self._set("MINIMAL", "recovered: latency in budget, detector healthy", snap)
                return self.tier, "recovered"
            if cpu > m["theta_hi"] or ram < m["r_min"]:
                self._lo_since = None
                self._hi_since = self._hi_since if self._hi_since is not None else now
                if now - self._hi_since >= m["dwell_s"]:
                    self._set(down(self.tier), f"cpu {cpu:.0f}% > {m['theta_hi']} for dwell", snap)
                    return self.tier, "down"
                return self.tier, "high load, waiting for dwell"
            if cpu < m["theta_lo"] and ram > m["r_ok"]:
                self._hi_since = None
                self._lo_since = self._lo_since if self._lo_since is not None else now
                if now - self._lo_since >= m["dwell_s"]:
                    self._set(up(self.tier), f"cpu {cpu:.0f}% < {m['theta_lo']} for dwell", snap)
                    return self.tier, "up"
                return self.tier, "low load, waiting for dwell"
            self._hi_since = self._lo_since = None
            return self.tier, "hysteresis band: keep"

    # ---- background thread ----------------------------------------------------------
    def start(self) -> None:
        def loop():
            while not self._stop.wait(self.cfg["interval_s"]):
                self.tick()
        self._thread = threading.Thread(target=loop, name="M5-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
