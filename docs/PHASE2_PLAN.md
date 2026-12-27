# Phase-2 pending-work plan (remaining ~30 %)

Phase 1 delivers the full M1–M8 pipeline in **replay mode** on pre-computed window features,
evaluated in scenarios S1–S6 against two baselines. Phase 2 moves it onto real data and hardware.

| # | Work item | Why it is needed | Done when |
|---|---|---|---|
| P2-1 | Train and evaluate on the real **CIC_IoMT_2024_WiFi_MQTT** and **IoMT-IND2026** files | Phase-1 numbers come from synthetic stand-in data | `models/*/metadata.json` shows `synthetic: false`; report regenerated |
| P2-2 | **Live feature extraction** in M3 from packets (pcap / interface) instead of dataset records | Replay mode cannot measure feature-extraction cost | M3 computes the 44 features (or the tier subset) from a sliding window; cost per window logged |
| P2-3 | Deploy on a **Raspberry Pi 4/5** gateway with Mosquitto MQTT | Container limits only approximate a Pi | S1–S6 re-run on the Pi; CPU/RAM/latency compared with the container |
| P2-4 | **Cross-dataset check** with IoMT-TrafficData (Areia et al., 2024) | Tests generalisation beyond one testbed | FULL/REDUCED trained on CICIoMT2024 evaluated on IoMT-TrafficData flows |
| P2-5 | **Tune Table VII parameters** (B, θ_hi/θ_lo, dwell, τ, K, α) from measurements | Current values are starting points | parameter sweep table + chosen values justified in the report |
| P2-6 | **BLE traffic** (CICIoMT2024 Bluetooth part) | DataPort entry used here covers Wi-Fi/MQTT only | BLE DoS windows detected by a separate small model |
| P2-7 | **SOC / clinician dashboard** (web) reading `metrics.sqlite` and `alerts.jsonl` live | Alerts are currently files + HTML report | dashboard shows alerts, SHAP top features, current tier |
| P2-8 | **Live MQTT authentication** (HMAC keys per device) | HMAC check exists but devices in replay are unsigned | signed telemetry end to end; unsigned packets held |

## Risks
- Full CICIoMT2024 is large: train with `--max-rows-per-file`, keep the test split untouched.
- IoMT-IND2026 is simulated and its class balance is not published: report it separately.
- Python on a Pi may need the MINIMAL tier most of the time under floods; this is the behaviour the
  design intends, and the report must show the accuracy cost of it.
