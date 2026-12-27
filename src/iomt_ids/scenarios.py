"""Test scenarios S1-S6 (design Section VIII-A) and the run harness.

Every scenario replays HELD-OUT test records (never training rows). Each is run
in three modes on identical traffic and hardware (FR9):
  tiered (proposed) | full (single full-model IDS) | noids (no IDS)

Rates are scaled to what a Python process can generate and are far below real
flood rates; the comparison between modes, not the absolute pps, is the point.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import load_config
from .gateway import Gateway, MODES
from .m1_ingest import Phase, RecordPool, TrafficReplayer
from .m4_detector import load_model_set

log = logging.getLogger(__name__)

ATTACKERS = ["attacker-01", "attacker-02", "attacker-03", "attacker-04"]


@dataclass
class Scenario:
    sid: str
    title: str
    model_set: str                      # "ciciomt" or "iomtind"
    phases: list[Phase]
    cpu_hog: tuple[float, float] | None = None
    notes: str = ""
    checks: list[str] = field(default_factory=list)


SCENARIOS: dict[str, Scenario] = {
    "S1": Scenario("S1", "Benign load at rising rate", "ciciomt",
                   [Phase(0, 1, 150, {"BENIGN": 1}, ramp_to_pps=1500)],
                   notes="False alarms and overhead with no attack; rate ramps 150 -> 1500 pps.",
                   checks=["no benign packet held by the fast path", "false-alarm rate low"]),
    "S2": Scenario("S2", "DoS / DDoS floods (+ MQTT floods)", "ciciomt",
                   [Phase(0, 1, 250, {"BENIGN": 1}),
                    Phase(0.2, 0.8, 2500, {"DOS": .4, "DDOS": .4, "MQTT": .2},
                          ATTACKERS + ["bedmon-03"])],
                   notes="Floods from four attackers and one compromised non-critical bed monitor.",
                   checks=["attack sources restricted", "fast-path overhead flat"]),
    "S3": Scenario("S3", "Reconnaissance scans", "ciciomt",
                   [Phase(0, 1, 250, {"BENIGN": 1}),
                    Phase(0.2, 0.8, 300, {"RECON": 1}, ["attacker-05"])],
                   checks=["recon windows detected"]),
    "S4": Scenario("S4", "ARP spoofing", "ciciomt",
                   [Phase(0, 1, 250, {"BENIGN": 1}),
                    Phase(0.2, 0.8, 200, {"SPOOFING": 1}, ["attacker-06"])],
                   checks=["spoofing windows detected"]),
    "S5": Scenario("S5", "Botnet and MITM (IoMT-IND2026 model set)", "iomtind",
                   [Phase(0, 1, 250, {"BENIGN": 1}),
                    Phase(0.2, 0.8, 600, {"BOTNET": .5, "MITM": .3, "DOS": .2},
                          ["bot-01", "bot-02", "bot-03", "mitm-01"])],
                   notes="Separate model set; results reported separately, never merged.",
                   checks=["botnet and MITM recall reported"]),
    "S6": Scenario("S6", "Forced overload (CPU hog) + compromised critical device", "ciciomt",
                   [Phase(0, 1, 250, {"BENIGN": 1}),
                    Phase(0.15, 0.85, 3000, {"DOS": .5, "DDOS": .5},
                          ATTACKERS + ["infusion-02"])],
                   cpu_hog=(0.3, 0.7),
                   notes="Busy threads steal CPU/GIL from 30% to 70% of the run; infusion-02 is "
                         "patient-critical and compromised.",
                   checks=["FAILSAFE entered and recovered", "zero patient-critical packets dropped"]),
}


def build_pool(models_dir: Path, seed: int) -> tuple[RecordPool, dict]:
    ms = load_model_set(models_dir)
    feats = ms["meta"]["features"]
    test = pd.read_pickle(models_dir / "test_records.pkl")
    return RecordPool(test[feats].to_numpy(), test["label"].to_numpy(), feats, seed), ms


def run_scenario(sid: str, mode: str, models_root: str | Path = "models", out_root: str | Path = "reports/runs",
                 config: str | Path | None = None, duration_s: float = 30.0, seed: int = 0) -> dict:
    if sid not in SCENARIOS:
        raise KeyError(f"Unknown scenario {sid}; choose from {list(SCENARIOS)}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    sc = SCENARIOS[sid]
    cfg = load_config(config)
    mdir = Path(models_root) / sc.model_set
    pool, ms = build_pool(mdir, seed)
    run_dir = Path(out_root) / f"{sid}_{mode}"
    meta = {"scenario": sid, "title": sc.title, "model_set": sc.model_set, "duration_s": duration_s,
            "synthetic_data": ms["meta"].get("synthetic", False), "seed": seed,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "notes": sc.notes, "checks": sc.checks}
    gw = Gateway(cfg, ms, pool, mode, run_dir, meta)
    replayer = TrafficReplayer(pool, sc.phases, duration_s, cfg["gateway"]["window_packets"], seed)
    log.info("running %s (%s) for %.0fs", sid, mode, duration_s)
    return gw.run(replayer, cpu_hog=sc.cpu_hog, duration_s=duration_s)


def run_all(scenarios: list[str] | None = None, modes: list[str] | None = None,
            models_root="models", out_root="reports/runs", config=None, duration_s=30.0, seed=0,
            progress=print) -> list[dict]:
    results = []
    for sid in scenarios or list(SCENARIOS):
        if not (Path(models_root) / SCENARIOS[sid].model_set / "metadata.json").exists():
            progress(f"[skip] {sid}: model set '{SCENARIOS[sid].model_set}' not trained")
            continue
        for mode in modes or list(MODES):
            t0 = time.time()
            s = run_scenario(sid, mode, models_root, out_root, config, duration_s, seed)
            d = dict(s.get("detection", {}))
            if d.get("binary_detection_rate", "-") is None:
                d["binary_detection_rate"] = "n/a"
            progress(f"[done] {sid:<3} {mode:<7} {time.time() - t0:5.1f}s  "
                     f"pkts={s['fast_path']['packets_in']:>6}  windows={d.get('windows', 0):>5}  "
                     f"DR={d.get('binary_detection_rate', '-')}  FAR={d.get('false_alarm_rate', '-')}  "
                     f"lag_p95={d.get('lag_ms_p95', '-')}ms  switches={s['resources']['tier_switches']}")
            results.append(s)
    (Path(out_root) / "index.json").write_text(json.dumps(
        [{"scenario": r["meta"]["scenario"], "mode": r["meta"]["mode"]} for r in results], indent=2))
    return results
