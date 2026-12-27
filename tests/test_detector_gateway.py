"""TC-DET (M4/M7, trained models) and TC-INT (end-to-end gateway). Marked slow."""
import json
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from iomt_ids.config import load_config
from iomt_ids.gateway import Gateway
from iomt_ids.m1_ingest import Phase, RecordPool, TrafficReplayer
from iomt_ids.m3_features import FeatureExtractor
from iomt_ids.m4_detector import ModelLoadError, RuleSet, TieredDetector, load_model_set
from iomt_ids.m7_explainer import Explainer, shap_row_for_class
from iomt_ids.train import feature_importance_from_shap

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def ms(tiny_models):
    return load_model_set(tiny_models)


@pytest.fixture(scope="module")
def pool(tiny_models, ms):
    test = pd.read_pickle(tiny_models / "test_records.pkl")
    feats = ms["meta"]["features"]
    return RecordPool(test[feats].to_numpy(), test["label"].to_numpy(), feats, seed=0)


@pytest.fixture()
def detector(ms, pool):
    ex = FeatureExtractor(ms["preprocessor"], pool.features, pool.columns)
    return TieredDetector(ms["models"], RuleSet(ms["rules"], pool.columns), ex, 100.0, 0.5)


def window(rid, t_complete=None, src="attacker"):
    return SimpleNamespace(record_id=rid, src=src, label="DOS", critical=False,
                           t_complete=time.perf_counter() if t_complete is None else t_complete)


# ---------------------------------------------------------------- unit: SHAP layouts (BUG-01)
@pytest.mark.parametrize("shape", [(5, 44, 6), (6, 5, 44), (5, 44)])
def test_tc_det_01_bug01_importance_any_shap_layout(shape):
    arr = np.random.default_rng(0).normal(size=shape)
    assert feature_importance_from_shap(arr, 44).shape == (44,)


def test_tc_det_02_bug01_list_layout_and_row_for_class():
    vals = [np.ones((3, 10)) * k for k in range(4)]
    assert feature_importance_from_shap(vals, 10).shape == (10,)
    assert shap_row_for_class(np.zeros((1, 10, 4)), 2, 10).shape == (10,)


# ---------------------------------------------------------------- models
def test_tc_det_03_tier_feature_counts(ms):
    assert len(ms["models"]["FULL"].features) == 44
    assert len(ms["models"]["REDUCED"].features) == 15
    assert len(ms["models"]["MINIMAL"].features) == 8


def test_tc_det_04_missing_model_set(tmp_path):
    with pytest.raises(ModelLoadError):
        load_model_set(tmp_path)


def test_tc_det_05_bug02_fast_tree_matches_sklearn(ms, pool):
    m = ms["models"]["MINIMAL"]
    ex = FeatureExtractor(ms["preprocessor"], pool.features, pool.columns)
    for rid in range(0, 300, 7):
        x = ex.extract(rid, m.features)
        ref = m.binary.predict_proba(x)[0, m._attack_col]
        assert m.predict_binary(x) == pytest.approx(ref)
        assert m.predict_class(x)[0] == str(m.multi.predict(x)[0])


def test_tc_det_06_minimal_is_cheapest(tiny_models):
    b = json.loads((tiny_models / "benchmark.json").read_text())
    assert b["MINIMAL"]["latency_ms_p50"] < b["FULL"]["latency_ms_p50"]
    assert b["MINIMAL"]["size_kb"] < b["REDUCED"]["size_kb"] < b["FULL"]["size_kb"] * 1.5


def test_tc_det_07_detects_every_tier(detector, pool):
    for tier in ("FULL", "REDUCED", "MINIMAL"):
        d = detector.detect(window(5), tier)
        assert d.tier == tier and d.path == "ml" and d.deadline_met and 0 <= d.score <= 1


def test_tc_det_08_failsafe_uses_rules(detector):
    d = detector.detect(window(5), "FAILSAFE")
    assert d.path == "rules" and d.tier == "FAILSAFE"


def test_tc_det_09_budget_exhausted_falls_back(detector):
    late = window(5, t_complete=time.perf_counter() - 1.0)       # waited 1 s > 100 ms
    d = detector.detect(late, "FULL")
    assert d.path == "rules" and d.deadline_met is False


def test_tc_det_10_bug06_baseline_measures_misses(ms, pool):
    ex = FeatureExtractor(ms["preprocessor"], pool.features, pool.columns)
    base = TieredDetector(ms["models"], RuleSet(ms["rules"], pool.columns), ex, 100.0, 0.5,
                          enforce_budget=False)
    d = base.detect(window(5, t_complete=time.perf_counter() - 1.0), "FULL")
    assert d.path == "ml" and d.deadline_met is False


def test_tc_det_11_unhealthy_detector_uses_rules(detector):
    detector.healthy = False
    assert detector.detect(window(5), "FULL").path == "rules"


def test_tc_det_12_offline_accuracy_reasonable(tiny_models):
    b = json.loads((tiny_models / "benchmark.json").read_text())
    assert b["FULL"]["detection_rate"] > 0.9 and b["FULL"]["false_alarm_rate"] < 0.15


def test_tc_det_13_explainer_returns_real_features(ms, pool):
    ex = FeatureExtractor(ms["preprocessor"], pool.features, pool.columns)
    e = Explainer(ms["models"], ex, top_k=5)
    assert e.warm_up() >= 0
    rows = e.explain_now(5, "REDUCED", "DOS")
    assert len(rows) == 5 and all(r["feature"] in ms["models"]["REDUCED"].features for r in rows)


def test_tc_det_14_explainer_rate_limit(ms, pool):
    ex = FeatureExtractor(ms["preprocessor"], pool.features, pool.columns)
    e = Explainer(ms["models"], ex, max_per_second=2)
    accepted = sum(e.submit(SimpleNamespace(path="ml"), 1) for _ in range(20))
    assert accepted == 2 and e.skipped == 18


# ---------------------------------------------------------------- integration
def run_gw(ms, pool, mode, tmp_path, phases, seconds=4.0, cpu_hog=None):
    cfg = load_config(overrides={"monitor": {"interval_s": 0.5}})
    gw = Gateway(cfg, ms, pool, mode, tmp_path / mode, {"scenario": "T", "title": "test"})
    return gw.run(TrafficReplayer(pool, phases, seconds, 10, seed=1), cpu_hog=cpu_hog)


FLOOD = [Phase(0, 1, 200, {"BENIGN": 1}),
         Phase(0.2, 0.9, 1500, {"DOS": .5, "DDOS": .5}, ["attacker-01", "infusion-02"])]


def test_tc_int_01_every_packet_accounted_and_critical_never_held(ms, pool, tmp_path):
    s = run_gw(ms, pool, "tiered", tmp_path, FLOOD)
    f = s["fast_path"]
    assert f["packets_in"] > 1000
    assert f["forwarded"] + f["held"] == f["packets_in"]
    assert f["critical_held"] == 0 and f["critical_forwarded"] > 0
    assert s["detection"]["windows"] > 100 and s["response"]["alerts"] >= 1


def test_tc_int_02_attacker_restricted_critical_alert_only(ms, pool, tmp_path):
    s = run_gw(ms, pool, "tiered", tmp_path, FLOOD)
    alerts = [json.loads(x) for x in (tmp_path / "tiered" / "alerts.jsonl").read_text().splitlines()]
    actions = {(a["src"], a["action"]) for a in alerts}
    assert ("attacker-01", "restricted") in actions
    assert ("infusion-02", "alert_only") in actions
    assert s["fast_path"]["held_reasons"].get("quarantined", 0) > 0


def test_tc_int_03_noids_forwards_everything(ms, pool, tmp_path):
    s = run_gw(ms, pool, "noids", tmp_path, FLOOD)
    assert s["fast_path"]["held"] == 0 and s["detection"]["windows"] == 0


def test_tc_int_04_full_baseline_never_adapts(ms, pool, tmp_path):
    s = run_gw(ms, pool, "full", tmp_path, FLOOD)
    assert set(s["detection"]["windows_by_tier"]) == {"FULL"} and s["resources"]["tier_switches"] == 0


def test_tc_int_05_outputs_written(ms, pool, tmp_path):
    run_gw(ms, pool, "tiered", tmp_path, [Phase(0, 1, 300, {"BENIGN": 1})], seconds=2.0)
    d = tmp_path / "tiered"
    assert (d / "summary.json").exists() and (d / "fwd_latency_us.npy").exists()
    con = sqlite3.connect(d / "metrics.sqlite")
    try:
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    finally:
        con.close()
    assert {"detections", "alerts", "tier_switches", "resources"} <= tables


def test_tc_int_06_benign_only_low_false_alarms(ms, pool, tmp_path):
    s = run_gw(ms, pool, "tiered", tmp_path, [Phase(0, 1, 400, {"BENIGN": 1})], seconds=3.0)
    assert s["detection"]["false_alarm_rate"] < 0.15
    assert s["fast_path"]["benign_packets_held"] == 0
