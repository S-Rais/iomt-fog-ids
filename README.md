# Resource-Aware Intrusion Detection for IoMT Fog Nodes

Major project — **Syed Rais (R23EH130)**, School of Computing Science and Engineering, REVA University.
Guide: Dr. Supreeth S.

A hospital gateway (fog node) must detect DoS/DDoS, spoofing, reconnaissance, MQTT abuse and
botnet-style traffic **within its limited CPU and memory, without the detector itself delaying
patient data**. This repository implements the Week-3 detailed design end to end:

```
packets ──► M1 ingest ──► M2 fast-path guard ──► FORWARD to hospital server   (never waits on ML)
                │                     ▲ restrict (non-critical only)
                ▼                     │
          flow windows ──► M3 features ──► M4 tiered detector ──► M6 response ──► M7 SHAP (async)
                                         ▲  FULL│REDUCED│MINIMAL│FAILSAFE           │
                                         └── M5 resource monitor (hysteresis)      ▼
                                                                         M8 metrics → report
```

| Module | File | Requirement |
|---|---|---|
| M1 Traffic ingestion & flow builder | `src/iomt_ids/m1_ingest.py` | FR1 |
| M2 Fast-path guard (rate limit, schema, vital plausibility, HMAC, quarantine) | `m2_fastpath.py` | FR2 |
| M3 Feature extractor (active tier only) | `m3_features.py` | FR3 |
| M4 Tiered detector (binary gate → multiclass; budget check → rules) | `m4_detector.py` | FR3, FR4, FR8 |
| M5 Resource monitor & tier selector (θ_hi/θ_lo, dwell, FAILSAFE) | `m5_monitor.py` | FR5, FR8 |
| M6 Response manager (EWMA, K windows, patient-critical guard) | `m6_response.py` | FR6 |
| M7 Explainer (SHAP top-k, rate-limited, off the fast path) | `m7_explainer.py` | FR10 |
| M8 Metrics logger (SQLite + JSON) and report | `m8_metrics.py`, `report.py` | FR7, FR9 |
| Offline training, tier building, benchmarking | `train.py` | FR4 |
| Scenarios S1–S6 × modes tiered / full / noids | `scenarios.py`, `gateway.py` | FR9 |

## Quick start (about 10 minutes, no dataset download needed)

```bash
git clone https://github.com/<your-user>/iomt-fog-ids.git
cd iomt-fog-ids
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

iomt-ids demo          # synthetic data -> train both model sets -> S1..S6 x 3 modes -> report
# open reports/report.html
```

Or step by step:

```bash
iomt-ids synth                                                   # SYNTHETIC stand-in data
iomt-ids train --dataset ciciomt --data data/synthetic/ciciomt2024
iomt-ids train --dataset iomtind --data data/synthetic/iomtind2026/original_data_iot.csv
iomt-ids benchmark --models models/ciciomt                       # tier table
iomt-ids simulate --scenario S6 --mode tiered --duration 30      # one scenario
iomt-ids run-all --duration 30                                   # all scenarios x modes
iomt-ids report                                                  # reports/report.html
iomt-ids explain --record 12 --tier REDUCED                      # SHAP for one window
pytest                                                           # 97 tests (pytest -m "not slow" for the quick ones)
```

`make demo`, `make test`, `make train` do the same (see `Makefile`).

## Using the real datasets

Both datasets are on **IEEE DataPort** and need a DataPort subscription (IEEE Society members have one).

| Dataset | DOI | Put files in | Train with |
|---|---|---|---|
| CIC_IoMT_2024_WiFi_MQTT (CICIoMT2024 Wi-Fi + MQTT) — primary | [10.21227/tq0p-ag21](https://dx.doi.org/10.21227/tq0p-ag21) | `data/ciciomt2024/` (any sub-folders; file names give the labels) | `iomt-ids train --dataset ciciomt --data data/ciciomt2024 --max-rows-per-file 20000` |
| IoMT-IND2026 — secondary (Botnet, MITM) | [10.21227/4kth-1953](https://dx.doi.org/10.21227/4kth-1953) | `data/iomtind2026/original_data_iot.csv` | `iomt-ids train --dataset iomtind --data data/iomtind2026` |

The full CICIoMT2024 release has millions of rows; `--max-rows-per-file` samples each file so
training fits in laptop RAM. The secondary dataset is **simulated (NS-3)**, is never merged with the
primary one, and its results are reported separately (scenario S5).

> **Synthetic data notice.** `iomt-ids synth` writes files with the same names and columns as the real
> releases so that the full pipeline runs without the subscription datasets. Class profiles are
> hand-set approximations. Every model trained on them is tagged `"synthetic": true` and the report
> shows a warning banner. Re-run on the real datasets before quoting any number.

## Running in a CPU- and memory-limited container (Raspberry Pi-class envelope)

```bash
docker compose run --rm gateway iomt-ids demo --duration 20      # cpus: 1.0, memory: 1g
```

`m5_monitor.effective_cpus()` reads the cgroup CPU quota, so the CPU % that drives tier switching is
measured against the container limit, not the host.

## Configuration

`configs/gateway.yaml` holds every tunable value (latency budget B = 100 ms, θ_hi = 80 %, θ_lo = 60 %,
dwell = 5 s, τ = 0.5, K = 3, α = 0.5, patient-critical device list, fast-path limits). These are
**starting points** to be fixed from on-device benchmarks.

## Outputs

| Path | Content |
|---|---|
| `models/<set>/{FULL,REDUCED,MINIMAL}.joblib` | tier models (binary gate + multiclass) |
| `models/<set>/benchmark.json` | accuracy, per-class recall, macro-F1, p50/p95 latency, size, envelope check |
| `models/<set>/rules.json` | FAILSAFE threshold rules |
| `models/<set>/feature_ranking.json` | SHAP ranking (REDUCED = top 15, MINIMAL = top 8) |
| `reports/runs/<S>_<mode>/summary.json` | joint detection + resource summary of one run |
| `reports/runs/<S>_<mode>/metrics.sqlite` | every detection, alert, tier switch, resource sample |
| `reports/runs/<S>_<mode>/alerts.jsonl` | alerts with SHAP top features |
| `reports/report.html` + `reports/figures/` | comparison tables and charts |

## Sample results (already in the repo)

`docs/sample_results/report.html` is the report of a full run (6 scenarios × 3 modes, 30 s each) on the
synthetic stand-in data, with `comparison.json`, both `benchmark_*.json` files and every run's
`summary.json`. Headline from scenario S6 (forced overload): the single full-model baseline's p95
detection lag was 9,082 ms with 74 % deadline misses; the tiered design kept it to 49 ms (1.5 % misses)
by stepping down tiers, at a lower detection rate (0.898 vs 0.995). Under normal load (S1–S5) the
tiered design never needed to switch and matched the full model. Zero patient-critical packets were
held in any run.

## Project status (Phase 1)

| Task | Scope | Status |
|---|---|---|
| Task 4 — core implementation (~30 %) | M1–M4, data loaders, training, tier benchmark | done |
| Task 5 — complete, refine, debug (~55 %) | M5–M8, error handling, bug fixes (see `docs/DEV_LOG.md`) | done |
| Task 6 — test design & testing | 97 pytest cases: functional, edge, negative, regression | done |
| Task 7 — integration & Phase-1 checkpoint (~70 %) | gateway integration, S1–S6 × 3 modes, report | done |
| Phase 2 | live packet capture, real Raspberry Pi, BLE, real datasets, dashboard | `docs/PHASE2_PLAN.md` |

## Repository layout

```
configs/            gateway.yaml
data/               put real datasets here (synthetic data is generated into data/synthetic)
docs/               DEV_LOG.md (bugs + root causes), PHASE2_PLAN.md, TEST_PLAN.md, sample_results/
models/             trained model sets (generated)
reports/            run outputs and report.html (generated)
scripts/            run_all.sh, make_screenshots.py
src/iomt_ids/       the package (M1–M8, training, gateway, CLI)
tests/              pytest suite
```

## Uploading this project to GitHub

```bash
cd iomt-fog-ids
git init
git add .
git commit -m "Phase-1: resource-aware IoMT fog-node IDS (Tasks 4-7)"
git branch -M main
git remote add origin https://github.com/<your-user>/iomt-fog-ids.git   # create the empty repo on GitHub first
git push -u origin main
```

`.gitignore` keeps generated data, trained models and run outputs out of Git; anyone who clones the
repo regenerates them with `iomt-ids demo`. The CI workflow in `.github/workflows/ci.yml` runs the
tests on every push.

## Licence

MIT — see `LICENSE`.
