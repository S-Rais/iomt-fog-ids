"""Gateway controller: wires M1-M8 together (design Fig. 1, Fig. 7).

Threads
  main      : M1 replay -> M2 fast path -> forward (never waits on ML) -> M1 flow builder
  M4 worker : slow path, one detection per closed window (bounded queue)
  M5 monitor: tier selection every interval
  M7 worker : SHAP explanations for alerts
Modes
  tiered : the proposed design (adaptive tiers + FAILSAFE + budget check)
  full   : baseline - single FULL model, no adaptation, no budget check
  noids  : baseline - forward everything, no guard, no detection
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from .m1_ingest import FlowBuilder, TrafficReplayer
from .m2_fastpath import FORWARD, FORWARD_ALERT, FastPathGuard
from .m3_features import FeatureExtractor
from .m4_detector import FAILSAFE, RuleSet, TieredDetector
from .m5_monitor import LatencyTracker, ResourceMonitor
from .m6_response import ResponseManager
from .m7_explainer import Explainer
from .m8_metrics import MetricsLogger

log = logging.getLogger(__name__)
MODES = ("tiered", "full", "noids")


class HospitalServer:
    """Stand-in for the hospital server: receives forwarded packets."""

    def __init__(self):
        self.received = 0

    def receive(self, pkt) -> None:
        self.received += 1


class CpuHog:
    """Busy threads that steal CPU (and the GIL) to force overload in scenario S6."""

    def __init__(self, threads: int = 2):
        self.n, self._stop, self._threads = threads, threading.Event(), []

    def start(self):
        def burn():
            x = 0
            while not self._stop.is_set():
                for i in range(20000):
                    x += i * i
        self._stop.clear()
        self._threads = [threading.Thread(target=burn, daemon=True) for _ in range(self.n)]
        for t in self._threads:
            t.start()

    def stop(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1)


class Gateway:
    def __init__(self, cfg: dict, model_set: dict, pool, mode: str, run_dir: str | Path,
                 run_meta: dict | None = None, enforce_budget: bool | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg, self.mode, self.pool = cfg, mode, pool
        g = cfg["gateway"]
        self.budget_ms = float(g["latency_budget_ms"])
        critical = set(cfg["response"]["critical_devices"])
        self.critical = critical
        self.server = HospitalServer()
        self.flows = FlowBuilder(int(g["window_packets"]))
        self.guard = FastPathGuard(cfg["fast_path"], critical)
        self.metrics = MetricsLogger(run_dir, {**(run_meta or {}), "mode": mode,
                                               "budget_ms": self.budget_ms})
        self.slow_q: queue.Queue = queue.Queue(maxsize=int(g["slow_queue_max"]))
        self.latency = LatencyTracker(int(cfg["monitor"]["p95_window"]))
        self.detector = None
        self.monitor = None
        self.response = None
        self.explainer = None
        if mode != "noids":
            extractor = FeatureExtractor(model_set["preprocessor"], pool.features, pool.columns)
            rules = RuleSet(model_set["rules"], pool.columns)
            self.enforce_budget = (mode == "tiered") if enforce_budget is None else enforce_budget
            # BUG-06: the baseline used budget_ms = inf, which also hid its deadline misses.
            # Now the budget is always measured and only ENFORCED in tiered mode.
            self.detector = TieredDetector(model_set["models"], rules, extractor, self.budget_ms,
                                           float(cfg["detector"]["attack_threshold"]),
                                           enforce_budget=self.enforce_budget)
            self.detector.health_check()
            self.detector.warm_up()
            self.response = ResponseManager(cfg["response"], restrict_fn=self.guard.restrict)
            ex = cfg["explainer"]
            self.explainer = Explainer(model_set["models"], extractor, ex["top_k"],
                                       ex["max_per_second"], ex["enabled"])
            self.warmup_ms = self.explainer.warm_up()
            self.monitor = ResourceMonitor(cfg["monitor"], self.budget_ms, self.latency,
                                           is_healthy=self._healthy, queue_depth=self.slow_q.qsize,
                                           adaptive=(mode == "tiered"))
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None

    # ---- slow path ---------------------------------------------------------------------
    def _healthy(self) -> bool:
        return bool(self.detector and self.detector.healthy and self._worker and self._worker.is_alive())

    def _slow_loop(self):
        while not (self._stop.is_set() and self.slow_q.empty()):
            try:
                window = self.slow_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                tier = self.monitor.current()
                det = self.detector.detect(window, tier)
                self.latency.add(det.lag_ms)
                self.metrics.detection(det)
                alert = self.response.evaluate(det)
                if alert is not None:
                    self.explainer.submit(alert, det.record_id)
            except Exception:  # noqa: BLE001 - the slow path must never take the node down
                log.exception("slow path error; window skipped")

    # ---- main loop -------------------------------------------------------------------
    def run(self, replayer: TrafficReplayer, cpu_hog: tuple[float, float] | None = None,
            duration_s: float | None = None) -> dict:
        hog = CpuHog() if cpu_hog else None
        hog_on = False
        if self.detector:
            self._worker = threading.Thread(target=self._slow_loop, name="M4-slow-path", daemon=True)
            self._worker.start()
            self.monitor.start()
            self.explainer.start()
        t_start = time.perf_counter()
        duration = duration_s or replayer.duration_s
        last_evict = t_start
        for pkt in replayer.stream():
            now = time.perf_counter()
            if hog:
                frac = (now - t_start) / duration
                if not hog_on and cpu_hog[0] <= frac < cpu_hog[1]:
                    hog.start(); hog_on = True
                elif hog_on and frac >= cpu_hog[1]:
                    hog.stop(); hog_on = False
            critical = pkt.src in self.critical
            if self.mode == "noids":
                self.server.receive(pkt)
                self.metrics.packet(pkt, FORWARD, "ok", (time.perf_counter() - pkt.t_arrival) * 1e6, critical)
                continue
            decision, verdict = self.guard.decide(pkt, now)
            if decision in (FORWARD, FORWARD_ALERT):
                self.server.receive(pkt)                       # forwarded BEFORE any detection
                self.metrics.packet(pkt, decision, verdict.reason,
                                    (time.perf_counter() - pkt.t_arrival) * 1e6, critical)
            else:
                self.metrics.packet(pkt, decision, verdict.reason, None, critical)
            window = self.flows.update(pkt)
            if window is not None:
                window.critical = window.src in self.critical
                try:
                    self.slow_q.put_nowait(window)
                except queue.Full:
                    self.metrics.windows_dropped += 1
            if now - last_evict > 1.0:
                for w in self.flows.evict_idle(now):
                    w.critical = w.src in self.critical
                    try:
                        self.slow_q.put_nowait(w)
                    except queue.Full:
                        self.metrics.windows_dropped += 1
                last_evict = now
        if hog_on:
            hog.stop()
        return self._finish(time.perf_counter() - t_start)

    def _finish(self, elapsed: float) -> dict:
        alerts, switches, samples = [], [], []
        if self.detector:
            self._stop.set()
            deadline = time.perf_counter() + 10
            while not self.slow_q.empty() and time.perf_counter() < deadline:
                time.sleep(0.05)
            self._worker.join(timeout=5)
            self.metrics.windows_unprocessed = self.slow_q.qsize()
            self.monitor.stop()
            self.explainer.stop()
            alerts, switches, samples = self.response.alerts, self.monitor.switches, self.monitor.samples
        # tier timeline relative to the run start
        t0 = samples[0].t if samples else 0.0
        timeline = [{"t": round(x.t - t0, 2), "cpu": round(x.cpu, 1), "p95_ms": round(x.p95_ms, 2),
                     "queue": x.queue} for x in samples]
        for sw in switches:
            sw["t_rel"] = round(sw["t"] - t0, 2)
        extra = {"run": {"elapsed_s": round(elapsed, 2), "server_received": self.server.received,
                         "explanations_done": self.explainer.done if self.explainer else 0,
                         "explanations_skipped_rate_limit": self.explainer.skipped if self.explainer else 0,
                         "watch_events": self.response.watch_events if self.response else 0,
                         "repeat_alerts_suppressed": self.response.suppressed_repeats if self.response else 0,
                         "final_tier": self.monitor.current() if self.monitor else None,
                         "explainer_warmup_ms": round(getattr(self, "warmup_ms", 0.0), 1)},
                 "timeline": timeline}
        return self.metrics.summarise(alerts, switches, samples, extra)


__all__ = ["Gateway", "MODES", "FAILSAFE"]
