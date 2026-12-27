"""M1 - Traffic ingestion and flow builder (FR1).

Replay mode: CICIoMT2024 / IoMT-IND2026 records are pre-computed window-level
feature rows. The replayer turns each held-out test record into ``window_packets``
lightweight packets from one source device (sizes, protocols and, for MQTT
telemetry, a vital-sign payload consistent with that record). The fast path (M2)
sees every packet; the flow builder closes a window when a source has sent
``window_packets`` packets and hands the record's features to the slow path.

Live capture from a network interface (pcap -> features) is Phase-2 work.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

BENIGN_DEVICES = ["ecg-01", "ecg-02", "spo2-01", "spo2-02", "infusion-01", "infusion-02",
                  "bedmon-01", "bedmon-02", "bedmon-03", "tablet-01"]
TELEMETRY_PREFIXES = ("ecg", "spo2", "infusion", "bedmon")


@dataclass(slots=True)
class Packet:
    seq: int
    src: str
    proto: str
    size: int
    t_arrival: float                 # perf_counter() when the packet reached the gateway
    record_id: int                   # row of the replay record pool this packet belongs to
    label: str                       # ground truth, used only for evaluation
    payload: bytes | None = None
    flags: str = ""


@dataclass(slots=True)
class FlowWindow:
    src: str
    record_id: int
    label: str
    n_packets: int
    t_first: float
    t_complete: float
    critical: bool = False


@dataclass
class _Open:
    record_id: int
    label: str
    t_first: float
    n: int = 0


class FlowBuilder:
    """Groups packets per source into fixed-size windows."""

    def __init__(self, window_packets: int = 10, idle_timeout_s: float = 5.0):
        if window_packets < 1:
            raise ValueError("window_packets must be >= 1")
        self.window_packets = window_packets
        self.idle_timeout_s = idle_timeout_s
        self._open: dict[str, _Open] = {}
        self.windows_closed = 0
        self.windows_evicted = 0

    def update(self, pkt: Packet) -> FlowWindow | None:
        cur = self._open.get(pkt.src)
        if cur is None or cur.record_id != pkt.record_id:
            # a new record from this source starts a new window (replay alignment)
            cur = _Open(pkt.record_id, pkt.label, pkt.t_arrival)
            self._open[pkt.src] = cur
        cur.n += 1
        if cur.n >= self.window_packets:
            del self._open[pkt.src]
            self.windows_closed += 1
            return FlowWindow(pkt.src, cur.record_id, cur.label, cur.n, cur.t_first, time.perf_counter())
        return None

    def evict_idle(self, now: float | None = None) -> list[FlowWindow]:
        """Close windows whose source went quiet (partial windows)."""
        now = time.perf_counter() if now is None else now
        out = []
        for src, cur in list(self._open.items()):
            if now - cur.t_first > self.idle_timeout_s:
                del self._open[src]
                self.windows_evicted += 1
                out.append(FlowWindow(src, cur.record_id, cur.label, cur.n, cur.t_first, now))
        return out

    @property
    def open_flows(self) -> int:
        return len(self._open)


@dataclass
class Phase:
    """One part of a scenario: from start_frac to end_frac of the run."""
    start_frac: float
    end_frac: float
    rate_pps: float
    mix: dict[str, float]                       # gateway class -> weight
    attack_sources: list[str] = field(default_factory=lambda: ["attacker-01"])
    ramp_to_pps: float | None = None            # linear ramp of the rate inside the phase


class RecordPool:
    """Held-out records grouped by class, sampled with replacement."""

    def __init__(self, features: np.ndarray, labels: np.ndarray, columns: list[str], seed: int = 0):
        self.features = np.asarray(features, dtype=float)
        self.labels = np.asarray(labels)
        self.columns = list(columns)
        self.by_class = {c: np.flatnonzero(self.labels == c) for c in np.unique(self.labels)}
        self.rng = np.random.default_rng(seed)
        self._col = {c: i for i, c in enumerate(self.columns)}

    def sample(self, cls: str) -> int:
        idx = self.by_class.get(cls)
        if idx is None or len(idx) == 0:
            raise KeyError(f"No replay records for class {cls!r}")
        return int(idx[self.rng.integers(len(idx))])

    def value(self, record_id: int, column: str, default: float = 0.0) -> float:
        i = self._col.get(column)
        return default if i is None else float(self.features[record_id, i])


class TrafficReplayer:
    """Generates paced packets for a scenario (one thread: the gateway main loop)."""

    def __init__(self, pool: RecordPool, phases: list[Phase], duration_s: float,
                 window_packets: int = 10, seed: int = 0, benign_devices: list[str] | None = None):
        self.pool, self.phases, self.duration_s = pool, phases, duration_s
        self.window_packets = window_packets
        self.rng = np.random.default_rng(seed)
        self.benign_devices = benign_devices or BENIGN_DEVICES
        self._seq = 0
        self._pending: deque[Packet] = deque()

    # ---- packet synthesis consistent with the record --------------------------------
    def _protocol(self, rid: int, src: str, label: str) -> str:
        if "proto_TCP" in self.pool._col:  # IoMT-IND2026 schema
            for p in ("MQTT", "UDP", "TCP"):
                if self.pool.value(rid, f"proto_{p}") > 0.5:
                    return p
            return "TCP"
        weights = np.array([max(self.pool.value(rid, k), 0) for k in ("TCP", "UDP", "ICMP", "ARP")])
        proto = "TCP" if weights.sum() <= 0 else ("TCP", "UDP", "ICMP", "ARP")[
            int(self.rng.choice(4, p=weights / weights.sum()))]
        if proto == "TCP" and (label == "MQTT" or (label == "BENIGN" and src.startswith(TELEMETRY_PREFIXES))):
            return "MQTT"
        return proto

    def _payload(self, src: str, proto: str, rid: int, label: str) -> bytes | None:
        if proto != "MQTT":
            return None
        if label == "MQTT" and self.rng.random() < 0.5:
            # malformed / abusive MQTT payloads
            return bytes(self.rng.integers(0, 255, int(self.rng.integers(5, 60))).astype(np.uint8))
        vitals = {"dev": src, "heart_rate": float(np.clip(self.rng.normal(76, 9), 40, 180)),
                  "spo2": float(np.clip(self.rng.normal(97, 1.5), 85, 100)),
                  "temp_c": float(np.clip(self.rng.normal(36.9, .3), 35, 40))}
        return json.dumps(vitals).encode()

    def _emit_record(self, phase: Phase, now: float) -> None:
        weights = np.array(list(phase.mix.values()), dtype=float)
        cls = list(phase.mix)[int(self.rng.choice(len(weights), p=weights / weights.sum()))]
        rid = self.pool.sample(cls)
        if cls == "BENIGN":
            src = self.benign_devices[int(self.rng.integers(len(self.benign_devices)))]
        else:
            src = phase.attack_sources[int(self.rng.integers(len(phase.attack_sources)))]
        avg = self.pool.value(rid, "AVG", self.pool.value(rid, "Packet_Size", 200.0))
        std = self.pool.value(rid, "Std", 0.1 * avg)
        for _ in range(self.window_packets):
            proto = self._protocol(rid, src, cls)
            size = int(np.clip(self.rng.normal(avg, max(std, 1.0)), 40, 1500))
            self._seq += 1
            self._pending.append(Packet(self._seq, src, proto, size, 0.0, rid, cls,
                                        self._payload(src, proto, rid, cls)))

    def phase_at(self, frac: float) -> Phase | None:
        for ph in self.phases:
            if ph.start_frac <= frac < ph.end_frac:
                return ph
        return None

    def rate_at(self, frac: float) -> float:
        total = 0.0
        for ph in self.phases:
            if ph.start_frac <= frac < ph.end_frac:
                r = ph.rate_pps
                if ph.ramp_to_pps is not None:
                    pos = (frac - ph.start_frac) / max(ph.end_frac - ph.start_frac, 1e-9)
                    r = ph.rate_pps + (ph.ramp_to_pps - ph.rate_pps) * pos
                total += r
        return total

    def stream(self) -> Iterator[Packet]:
        """Yield packets paced in real time; overlapping phases add their rates."""
        start = time.perf_counter()
        emitted = 0.0
        budget = 0.0
        last = start
        while True:
            now = time.perf_counter()
            elapsed = now - start
            if elapsed >= self.duration_s:
                return
            frac = elapsed / self.duration_s
            budget += self.rate_at(frac) * (now - last)
            last = now
            while budget >= 1.0:
                if not self._pending:
                    active = [ph for ph in self.phases if ph.start_frac <= frac < ph.end_frac]
                    if not active:
                        break
                    rates = np.array([ph.rate_pps for ph in active])
                    ph = active[int(self.rng.choice(len(active), p=rates / rates.sum()))]
                    self._emit_record(ph, now)
                pkt = self._pending.popleft()
                pkt.t_arrival = time.perf_counter()
                budget -= 1.0
                emitted += 1
                yield pkt
            time.sleep(0.0005)
