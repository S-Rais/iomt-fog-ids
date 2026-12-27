"""TC-MON (M5 tier selection, Algorithm 1) and TC-RSP (M6 response, Algorithm 2)."""
from types import SimpleNamespace

import pytest

from iomt_ids.m5_monitor import LatencyTracker, ResourceMonitor, down, effective_cpus, up
from iomt_ids.m6_response import ResponseManager


class Sampler:
    def __init__(self, cpu=10.0, ram=80.0):
        self.cpu, self.ram = cpu, ram

    def __call__(self):
        return self.cpu, self.ram


@pytest.fixture()
def mon(cfg, clock):
    s = Sampler()
    m = ResourceMonitor(cfg["monitor"], 100.0, LatencyTracker(50), sampler=s, clock=clock)
    m.s = s
    return m


def run(m, clock, seconds):
    for _ in range(int(seconds)):
        m.tick(); clock.advance(1.0)
    return m.current()


def test_tc_mon_01_step_down_needs_dwell(mon, clock):
    mon.s.cpu = 95
    assert run(mon, clock, 4) == "FULL"           # 4 s < dwell 5 s
    assert run(mon, clock, 3) == "REDUCED"


def test_tc_mon_02_one_step_at_a_time(mon, clock):
    mon.s.cpu = 95
    run(mon, clock, 6)
    assert mon.current() == "REDUCED"             # never jumps straight to MINIMAL
    assert run(mon, clock, 6) == "MINIMAL"
    assert run(mon, clock, 20) == "MINIMAL"       # floor


def test_tc_mon_03_hysteresis_band_keeps_tier(mon, clock):
    mon.s.cpu = 95; run(mon, clock, 6)
    mon.s.cpu = 70                                # between theta_lo=60 and theta_hi=80
    assert run(mon, clock, 30) == "REDUCED"


def test_tc_mon_04_step_up_when_quiet(mon, clock):
    mon.s.cpu = 95; run(mon, clock, 12)
    mon.s.cpu = 20
    assert run(mon, clock, 6) == "REDUCED" and run(mon, clock, 6) == "FULL"


def test_tc_mon_05_low_ram_steps_down(mon, clock):
    mon.s.ram = 5
    assert run(mon, clock, 6) == "REDUCED"


def test_tc_mon_06_latency_over_budget_failsafe_then_minimal(mon, clock):
    for _ in range(50):
        mon.latency.add(500.0)
    mon.tick()
    assert mon.current() == "FAILSAFE"
    mon.latency.clear(); clock.advance(1)
    mon.tick()
    assert mon.current() == "MINIMAL"             # recovery only to MINIMAL


def test_tc_mon_07_unhealthy_detector_failsafe(cfg, clock):
    m = ResourceMonitor(cfg["monitor"], 100.0, LatencyTracker(), sampler=Sampler(),
                        is_healthy=lambda: False, clock=clock)
    m.tick()
    assert m.current() == "FAILSAFE" and m.switches[-1]["reason"] == "detector unhealthy"


def test_tc_mon_08_baseline_never_switches(cfg, clock):
    m = ResourceMonitor(cfg["monitor"], 100.0, LatencyTracker(), sampler=Sampler(cpu=99), clock=clock,
                        adaptive=False)
    assert run(m, clock, 30) == "FULL" and not m.switches


def test_tc_mon_09_helpers():
    assert down("FULL") == "REDUCED" and down("MINIMAL") == "MINIMAL"
    assert up("MINIMAL") == "REDUCED" and up("FULL") == "FULL"
    assert effective_cpus() > 0
    t = LatencyTracker(10)
    assert t.p95() == 0.0
    for v in range(100):
        t.add(float(v))
    assert 98 <= t.p95() <= 99                    # rolling window keeps the last 10


# ---------------------------------------------------------------------- response
def det(src="attacker", label="DOS", score=0.9, tier="FULL", truth="DOS"):
    return SimpleNamespace(src=src, pred_label=label, score=score, tier=tier, path="ml", true_label=truth)


@pytest.fixture()
def rsp(cfg, clock):
    calls = []
    r = ResponseManager(cfg["response"], restrict_fn=lambda s, t: calls.append(s) or True, clock=clock)
    r.calls = calls
    return r


def test_tc_rsp_01_single_spike_no_action(rsp):
    assert rsp.evaluate(det()) is None and rsp.calls == []


def test_tc_rsp_02_sustained_attack_restricts(rsp):
    outs = [rsp.evaluate(det()) for _ in range(3)]
    assert outs[:2] == [None, None] and outs[2].action == "restricted" and rsp.calls == ["attacker"]


def test_tc_rsp_03_patient_critical_alert_only(rsp):
    a = [rsp.evaluate(det(src="ecg-01")) for _ in range(3)][-1]
    assert a.action == "alert_only" and a.patient_critical and rsp.calls == []


def test_tc_rsp_04_no_duplicate_alerts_while_restricted(rsp):
    for _ in range(30):
        rsp.evaluate(det())
    assert len(rsp.alerts) == 1


def test_tc_rsp_05_bug05_critical_alert_storm_suppressed(rsp, clock):
    for _ in range(300):
        rsp.evaluate(det(src="infusion-02"))
    assert len(rsp.alerts) == 1 and rsp.suppressed_repeats > 50
    clock.advance(31)                              # cooldown elapsed -> may alert again
    for _ in range(3):
        rsp.evaluate(det(src="infusion-02"))
    assert len(rsp.alerts) == 2


def test_tc_rsp_06_benign_evidence_decays(rsp):
    rsp.evaluate(det()); rsp.evaluate(det())
    for _ in range(5):
        rsp.evaluate(det(label="BENIGN", score=0.1))
    assert rsp.count["attacker"] == 0 and rsp.ewma["attacker"] < 0.5
