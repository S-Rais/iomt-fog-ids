# SENTINEL-FOG dashboard

A web dashboard for the project. It runs entirely offline from a single HTML file and replays the recorded gateway runs.

## Run it
1. Run the experiments once (`python -m iomt_ids run-all` or `scripts/run_all.sh`) so that `reports/runs/` and `models/ciciomt/` exist.
2. Double-click `run_dashboard.bat`, or run:
   ```
   python scripts/build_dashboard_data.py
   start dashboard\index.html
   ```
`build_dashboard_data.py` reads `reports/runs/*/summary.json`, `metrics.sqlite` and `alerts.jsonl`, plus `models/ciciomt/*.json`, and writes `dashboard/data.js`.

## Sections
- **Overview**: headline KPIs taken from the benchmark and the comparison of all 18 runs.
- **Command centre**: replays one run step by step. It shows the device-to-fog-node-to-EHR topology with packet flow, quarantine of attack sources, the alert-only treatment of patient-critical devices, the tier gauge, the CPU and p95-lag rings, a timeline you can scrub, the detection stream, SHAP-explained alerts and the tier-switch log.
- **Model lab**: the FULL, REDUCED, MINIMAL and FAILSAFE tiers, the confusion matrix, SHAP top-15 features, the FAILSAFE rules and per-class recall.
- **Tiered vs full**: the S6 overload comparison (p95 lag race and per-bin lag chart) and the table of all runs.

## Keys
`Space` play/pause · `1`–`6` choose a scenario · `T` / `F` / `N` choose tiered / full / no-IDS mode · `P` presentation (full-screen) mode.
URL options: `index.html?noboot&scen=S6&mode=tiered&t=12&play`
