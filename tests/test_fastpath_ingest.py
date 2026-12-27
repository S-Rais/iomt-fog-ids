"""TC-FP (M2 fast-path guard) and TC-ING (M1 flow builder)."""
import json

import pytest

from iomt_ids.m1_ingest import FlowBuilder, Packet
from iomt_ids.m2_fastpath import FORWARD, FORWARD_ALERT, HOLD, FastPathGuard, TokenBucket, sign_payload


def pkt(src="dev-1", proto="TCP", size=200, payload=None, rid=1, seq=1, label="BENIGN"):
    return Packet(seq, src, proto, size, 0.0, rid, label, payload)


@pytest.fixture()
def guard(cfg, clock):
    return FastPathGuard(cfg["fast_path"], {"ecg-01"}, clock=clock)


def test_tc_fp_01_token_bucket_burst_then_refill():
    b = TokenBucket(rate=10, capacity=5, now=0.0)
    assert sum(b.allow(0.0) for _ in range(10)) == 5     # burst capacity
    assert b.allow(0.05) is False                       # 0.5 token
    assert b.allow(0.2) is True                         # refilled


def test_tc_fp_02_valid_packet_forwarded(guard):
    assert guard.decide(pkt())[0] == FORWARD


@pytest.mark.parametrize("p,reason", [
    (dict(proto="SMB"), "protocol"),
    (dict(size=5), "size"),
    (dict(size=9000), "size"),
    (dict(proto="MQTT", payload=b"\x00\xff garbage"), "mqtt_schema"),
    (dict(proto="MQTT", payload=b"[1,2]"), "mqtt_schema"),
    (dict(proto="MQTT", payload=json.dumps({"heart_rate": 400}).encode()), "vital_implausible"),
    (dict(proto="MQTT", payload=json.dumps({"spo2": "high"}).encode()), "vital_type"),
])
def test_tc_fp_03_negative_checks(guard, p, reason):
    decision, verdict = guard.decide(pkt(**p))
    assert decision == HOLD and verdict.reason == reason


def test_tc_fp_04_plausible_vitals_pass(guard):
    body = json.dumps({"heart_rate": 72, "spo2": 98, "temp_c": 36.8}).encode()
    assert guard.decide(pkt(proto="MQTT", payload=body))[0] == FORWARD


def test_tc_fp_05_rate_limit_holds_flood(guard):
    out = [guard.decide(pkt(src="attacker"))[0] for _ in range(1000)]   # same instant
    assert out.count(FORWARD) == 600 and out.count(HOLD) == 400          # burst = 600


def test_tc_fp_06_critical_source_never_held(guard):
    out = {guard.decide(pkt(src="ecg-01", proto="SMB"))[0] for _ in range(5)}
    assert out == {FORWARD_ALERT}
    flood = [guard.decide(pkt(src="ecg-01"))[0] for _ in range(2000)]
    assert HOLD not in flood


def test_tc_fp_07_quarantine_and_expiry(guard, clock):
    assert guard.restrict("attacker", 30) is True
    assert guard.decide(pkt(src="attacker"))[1].reason == "quarantined"
    clock.advance(31)
    assert guard.decide(pkt(src="attacker"))[0] == FORWARD


def test_tc_fp_08_critical_cannot_be_quarantined(guard):
    assert guard.restrict("ecg-01", 30) is False
    assert guard.decide(pkt(src="ecg-01"))[0] == FORWARD


def test_tc_fp_09_hmac_authentication(cfg, clock):
    fp = dict(cfg["fast_path"], hmac_key="secret")
    g = FastPathGuard(fp, set(), clock=clock)
    good = sign_payload({"heart_rate": 70}, "secret")
    bad = sign_payload({"heart_rate": 70}, "wrong")
    unsigned = json.dumps({"heart_rate": 70}).encode()
    assert g.decide(pkt(proto="MQTT", payload=good))[0] == FORWARD
    assert g.decide(pkt(proto="MQTT", payload=bad))[1].reason == "auth"
    assert g.decide(pkt(proto="MQTT", payload=unsigned))[1].reason == "auth"


def test_tc_ing_01_window_closes_after_n_packets():
    fb = FlowBuilder(window_packets=3)
    assert fb.update(pkt(seq=1)) is None and fb.update(pkt(seq=2)) is None
    w = fb.update(pkt(seq=3))
    assert w is not None and w.n_packets == 3 and w.record_id == 1


def test_tc_ing_02_sources_are_independent():
    fb = FlowBuilder(window_packets=2)
    fb.update(pkt(src="a")); fb.update(pkt(src="b"))
    assert fb.update(pkt(src="a")).src == "a" and fb.open_flows == 1


def test_tc_ing_03_new_record_starts_new_window():
    fb = FlowBuilder(window_packets=3)
    fb.update(pkt(rid=1)); fb.update(pkt(rid=2)); fb.update(pkt(rid=2))
    assert fb.update(pkt(rid=2)).record_id == 2


def test_tc_ing_04_idle_flows_evicted():
    fb = FlowBuilder(window_packets=10, idle_timeout_s=1.0)
    p = pkt(); p.t_arrival = 0.0
    fb.update(p)
    out = fb.evict_idle(now=5.0)
    assert len(out) == 1 and out[0].n_packets == 1 and fb.windows_evicted == 1


def test_tc_ing_05_invalid_window_size():
    with pytest.raises(ValueError):
        FlowBuilder(window_packets=0)
