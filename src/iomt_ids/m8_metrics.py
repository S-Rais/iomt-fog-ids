"""M8 - Metrics and evaluation logger (FR7, FR9).

Collects, per run: forwarding latency of every forwarded packet, fast-path
decisions, every detection (lag, tier, outcome), alerts, tier switches and
resource samples. Writes them to SQLite + JSON and computes the joint
detection-plus-resource summary used by the report.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .labels import BENIGN


def _pct(arr, q):
    return float(np.percentile(arr, q)) if len(arr) else 0.0


class MetricsLogger:
    def __init__(self, run_dir: str | Path, run_meta: dict):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = run_meta
        self._lock = threading.Lock()
        self.fwd_latency_us: list[float] = []
        self.fwd_critical = 0
        self.held_critical = 0
        self.packets_in = 0
        self.decisions: Counter = Counter()
        self.reasons: Counter = Counter()
        self.held_by_label: Counter = Counter()
        self.benign_held_reasons: Counter = Counter()
        self.in_by_label: Counter = Counter()
        self.critical_failed_checks = 0
        self.detections: list = []
        self.windows_dropped = 0
        self.windows_unprocessed = 0

    # ---- fast path (single thread) ----------------------------------------------------
    def packet(self, pkt, decision: str, reason: str, fwd_latency_us: float | None, critical: bool):
        self.packets_in += 1
        self.decisions[decision] += 1
        self.in_by_label[pkt.label] += 1
        if reason != "ok":
            self.reasons[reason] += 1
        if fwd_latency_us is not None:
            self.fwd_latency_us.append(fwd_latency_us)
            if critical:
                self.fwd_critical += 1
        else:
            self.held_by_label[pkt.label] += 1
            if pkt.label == BENIGN:
                self.benign_held_reasons[reason] += 1
            if critical:
                self.held_critical += 1
        if critical and reason != "ok":
            self.critical_failed_checks += 1

    # ---- slow path ------------------------------------------------------------------
    def detection(self, det) -> None:
        with self._lock:
            self.detections.append(det)

    # ---- summary --------------------------------------------------------------------
    def summarise(self, alerts, switches, samples, extra: dict | None = None,
                  classes: list[str] | None = None) -> dict:
        dets = list(self.detections)
        y_true = np.array([d.true_label for d in dets])
        y_pred = np.array([d.pred_label for d in dets])
        lag = np.array([d.lag_ms for d in dets])
        tiers = Counter(d.tier for d in dets)
        paths = Counter(d.path for d in dets)
        s: dict = {"meta": self.meta}
        fw = np.array(self.fwd_latency_us)
        s["fast_path"] = {
            "packets_in": self.packets_in,
            "forwarded": int(self.decisions["forward"] + self.decisions["forward_alert"]),
            "forwarded_with_alert": int(self.decisions["forward_alert"]),
            "held": int(self.decisions["hold"]),
            "held_reasons": dict(self.reasons),
            "benign_packets_held": int(self.held_by_label[BENIGN]),
            "benign_packets_in": int(self.in_by_label[BENIGN]),
            "benign_held_reasons": dict(self.benign_held_reasons),
            "critical_forwarded": self.fwd_critical,
            "critical_held": self.held_critical,
            "critical_failed_checks_forwarded_anyway": self.critical_failed_checks,
            "fwd_latency_us_p50": round(_pct(fw, 50), 2),
            "fwd_latency_us_p95": round(_pct(fw, 95), 2),
            "fwd_latency_us_p99": round(_pct(fw, 99), 2),
            "fwd_latency_us_max": round(float(fw.max()) if len(fw) else 0.0, 2),
        }
        if len(dets):
            attack_true = y_true != BENIGN
            attack_pred = y_pred != BENIGN
            tp = int((attack_true & attack_pred).sum())
            fn = int((attack_true & ~attack_pred).sum())
            fp = int((~attack_true & attack_pred).sum())
            tn = int((~attack_true & ~attack_pred).sum())
            per_class = {}
            for c in sorted(set(y_true)):
                m = y_true == c
                per_class[c] = {"windows": int(m.sum()),
                                "recall": round(float((y_pred[m] == c).mean()), 4),
                                "detected_as_attack": round(float((y_pred[m] != BENIGN).mean()), 4)
                                if c != BENIGN else None}
            s["detection"] = {
                "windows": len(dets),
                # BUG-08: with no attack windows (S1) the rate is undefined, not 0
                "binary_detection_rate": round(tp / (tp + fn), 4) if tp + fn else None,
                "attack_windows": tp + fn,
                "false_alarm_rate": round(fp / max(fp + tn, 1), 4),
                "binary_accuracy": round((tp + tn) / len(dets), 4),
                "multiclass_accuracy": round(float((y_true == y_pred).mean()), 4),
                "per_class": per_class,
                "lag_ms_p50": round(_pct(lag, 50), 3),
                "lag_ms_p95": round(_pct(lag, 95), 3),
                "lag_ms_p99": round(_pct(lag, 99), 3),
                "lag_ms_max": round(float(lag.max()), 3),
                "deadline_miss_rate": round(float(np.mean([not d.deadline_met for d in dets])), 4),
                "inference_ms_p50": round(_pct([d.inference_ms for d in dets], 50), 4),
                "windows_by_tier": dict(tiers),
                "windows_by_path": dict(paths),
                "windows_dropped_queue_full": self.windows_dropped,
                "windows_unprocessed_at_stop": self.windows_unprocessed,
            }
        else:
            s["detection"] = {"windows": 0}
        s["response"] = {
            "alerts": len(alerts),
            "restricted": sum(a.action == "restricted" for a in alerts),
            "alert_only_patient_critical": sum(a.action == "alert_only" and a.patient_critical for a in alerts),
            "alerts_on_benign_truth": sum(a.true_label == BENIGN for a in alerts),
            "explained": sum(bool(a.top_features) for a in alerts),
        }
        cpu = np.array([x.cpu for x in samples]) if samples else np.array([0.0])
        s["resources"] = {"cpu_mean": round(float(cpu.mean()), 1), "cpu_max": round(float(cpu.max()), 1),
                          "samples": len(samples), "tier_switches": len(switches),
                          "switch_log": switches}
        if extra:
            s.update(extra)
        self._write(s, alerts, switches, samples)
        return s

    def _write(self, summary, alerts, switches, samples):
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        with (self.dir / "alerts.jsonl").open("w") as fh:
            for a in alerts:
                fh.write(json.dumps(a.to_dict(), default=str) + "\n")
        db = self.dir / "metrics.sqlite"
        if db.exists():
            db.unlink()
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE detections (record_id INT, src TEXT, true_label TEXT, pred_label TEXT,"
                    " score REAL, tier TEXT, path TEXT, inference_ms REAL, lag_ms REAL,"
                    " deadline_met INT, critical INT, t_done REAL, note TEXT)")
        con.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [tuple(asdict(d).values()) for d in self.detections])
        con.execute("CREATE TABLE tier_switches (t REAL, from_tier TEXT, to_tier TEXT, reason TEXT, cpu REAL, p95_ms REAL)")
        con.executemany("INSERT INTO tier_switches VALUES (?,?,?,?,?,?)",
                        [(s["t"], s["from"], s["to"], s["reason"], s["cpu"], s["p95_ms"]) for s in switches])
        con.execute("CREATE TABLE resources (t REAL, cpu REAL, ram_free REAL, p95_ms REAL, queue INT)")
        con.executemany("INSERT INTO resources VALUES (?,?,?,?,?)",
                        [(x.t, x.cpu, x.ram_free, x.p95_ms, x.queue) for x in samples])
        con.execute("CREATE TABLE alerts (alert_id INT, src TEXT, attack_class TEXT, confidence REAL,"
                    " tier TEXT, action TEXT, patient_critical INT, true_label TEXT, top_features TEXT)")
        con.executemany("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?)",
                        [(a.alert_id, a.src, a.attack_class, a.confidence, a.tier, a.action,
                          int(a.patient_critical), a.true_label, json.dumps(a.top_features)) for a in alerts])
        con.commit()
        con.close()
        np.save(self.dir / "fwd_latency_us.npy", np.array(self.fwd_latency_us, dtype=np.float32))
