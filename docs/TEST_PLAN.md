# Test plan and test catalogue (Task 6)

72 test functions, **97 executed cases** (parametrised cases counted). Run with `pytest -v`.
Fast unit tests only: `pytest -m "not slow"`. Coverage: `pytest --cov=iomt_ids`.

| Type | Cases |
|---|---|
| Functional | 49 |
| Negative | 26 |
| Edge | 15 |
| Regression | 7 |

Test IDs map to function names (`TC-FP-03` → `test_tc_fp_03_...`).

| ID | Module | Type | Cases | Input / condition | Expected result |
|---|---|---|---|---|---|
| TC-LBL-01 | Labels | Functional | 9 | Real CICIoMT2024 file names (Benign, DDoS, DoS, MQTT, Recon, ARP) map to the six gateway classes | Correct class for all 9 names |
| TC-LBL-02 | Labels | Edge | 1 | 'DDoS' file names are not mistaken for 'DoS' | DDOS vs DOS kept apart |
| TC-LBL-03 | Labels | Negative | 1 | Unknown file name | ValueError raised |
| TC-LBL-04 | Labels | Functional | 4 | IoMT-IND2026 labels Normal/DoS/MITM/Botnet | BENIGN/DOS/MITM/BOTNET |
| TC-LBL-05 | Labels | Negative | 1 | Unknown IoMT-IND2026 label (Ransomware) | ValueError raised |
| TC-CFG-01 | Config | Functional | 1 | Built-in defaults validate | theta_lo < theta_hi |
| TC-CFG-02 | Config | Functional | 1 | configs/gateway.yaml loads | budget = 100 ms |
| TC-CFG-03 | Config | Negative | 7 | Inverted hysteresis band, bad RAM floors, alpha=0, K=0, tau=1.5, budget=0, burst=0 | ConfigError for each |
| TC-CFG-04 | Config | Negative | 1 | Missing config file | ConfigError raised |
| TC-CFG-05 | Config | Edge | 1 | Partial override | Other defaults kept |
| TC-DAT-01 | Data | Functional | 1 | Feature list | Exactly 44 unique features |
| TC-DAT-02 | Data | Edge | 1 | Column aliases (Header-Length, Magnitude, ' Rate ') | Renamed to canonical names |
| TC-DAT-03 | Data | Functional | 1 | Loader on official folder layout, train split only | 6 classes; only train files |
| TC-DAT-04 | Data | Negative | 1 | Missing folder; CSV missing feature columns | FileNotFoundError / ValueError |
| TC-DAT-05 | Data | Functional | 1 | IoMT-IND2026 loader | Timestamp and Device_Type excluded (leakage) |
| TC-DAT-06 | Data | Edge | 1 | NaN, +inf and duplicate rows | Dropped and counted |
| TC-DAT-07 | Data | Functional | 1 | 70/15/15 split | Disjoint, stratified within 2 % |
| TC-DAT-08 | Data | Edge | 1 | Preprocessor stats and an unseen extreme value (1e9), constant column | Train-only stats; clipped; no divide-by-zero |
| TC-DAT-09 | Data | Negative | 1 | Column subset; NaN/inf input; unknown column | Finite output; KeyError for unknown |
| TC-FP-01 | M2 Fast path | Functional | 1 | Token bucket burst and refill | 5 of 10 allowed, refill after 0.2 s |
| TC-FP-02 | M2 Fast path | Functional | 1 | Valid packet | FORWARD |
| TC-FP-03 | M2 Fast path | Negative | 7 | Bad protocol, too small, too large, malformed MQTT, non-object JSON, heart_rate 400, non-numeric SpO2 | HOLD with the right reason each |
| TC-FP-04 | M2 Fast path | Functional | 1 | Plausible vitals | FORWARD |
| TC-FP-05 | M2 Fast path | Edge | 1 | 1,000 packets from one source in one instant | 600 forwarded (burst), 400 held |
| TC-FP-06 | M2 Fast path | Functional | 1 | Patient-critical source fails checks / floods | FORWARD_ALERT, never HOLD |
| TC-FP-07 | M2 Fast path | Functional | 1 | Quarantine and expiry after 30 s | Held, then forwarded |
| TC-FP-08 | M2 Fast path | Negative | 1 | Try to quarantine a critical device | Refused; still forwarded |
| TC-FP-09 | M2 Fast path | Functional | 1 | HMAC: valid, wrong key, unsigned | FORWARD / auth / auth |
| TC-ING-01 | M1 Ingest | Functional | 1 | Window closes after N packets | FlowWindow with N packets |
| TC-ING-02 | M1 Ingest | Functional | 1 | Interleaved sources | Independent windows |
| TC-ING-03 | M1 Ingest | Edge | 1 | New record from same source | New window starts |
| TC-ING-04 | M1 Ingest | Edge | 1 | Idle source | Partial window evicted |
| TC-ING-05 | M1 Ingest | Negative | 1 | window_packets = 0 | ValueError |
| TC-MON-01 | M5 Monitor | Functional | 1 | CPU 95 % for 4 s then 7 s | No switch before dwell; then REDUCED |
| TC-MON-02 | M5 Monitor | Functional | 1 | Sustained overload | One step at a time; floor at MINIMAL |
| TC-MON-03 | M5 Monitor | Edge | 1 | CPU 70 % (inside 60-80 band) for 30 s | Tier kept (hysteresis) |
| TC-MON-04 | M5 Monitor | Functional | 1 | Load drops to 20 % | Steps back up to FULL |
| TC-MON-05 | M5 Monitor | Functional | 1 | Free RAM 5 % | Steps down |
| TC-MON-06 | M5 Monitor | Functional | 1 | p95 lag 500 ms > budget, then recovery | FAILSAFE, then MINIMAL only |
| TC-MON-07 | M5 Monitor | Negative | 1 | Detector unhealthy | FAILSAFE with reason |
| TC-MON-08 | M5 Monitor | Functional | 1 | Baseline (non-adaptive) at 99 % CPU | Never switches |
| TC-MON-09 | M5 Monitor | Edge | 1 | down/up helpers, empty tracker, rolling window | Correct values |
| TC-RSP-01 | M6 Response | Edge | 1 | Single high-score window | No action |
| TC-RSP-02 | M6 Response | Functional | 1 | K = 3 sustained attack windows | Source restricted (found BUG-07) |
| TC-RSP-03 | M6 Response | Functional | 1 | Critical device sustained attack | alert_only, restrict never called (found BUG-07) |
| TC-RSP-04 | M6 Response | Edge | 1 | 30 windows while restricted | Exactly one alert |
| TC-RSP-05 | M6 Response | Regression | 1 | BUG-05: 300 windows from critical device; cooldown expiry | 1 alert, repeats suppressed; 2nd after cooldown |
| TC-RSP-06 | M6 Response | Edge | 1 | Attack evidence followed by benign windows | Counter resets, EWMA decays |
| TC-DET-01 | M4/M7 | Regression | 3 | BUG-01: SHAP layouts (n,f,c), (c,n,f), (n,f) | 44 importances each |
| TC-DET-02 | M4/M7 | Regression | 1 | BUG-01: list layout; one row for one class | Correct shapes |
| TC-DET-03 | M4 Detector | Functional | 1 | Tier feature counts | 44 / 15 / 8 |
| TC-DET-04 | M4 Detector | Negative | 1 | Load from empty folder | ModelLoadError |
| TC-DET-05 | M4 Detector | Regression | 1 | BUG-02: fast tree walk vs sklearn on 43 rows | Identical probabilities and classes |
| TC-DET-06 | M4 Detector | Functional | 1 | Tier cost ordering | MINIMAL fastest and smallest |
| TC-DET-07 | M4 Detector | Functional | 1 | Detect in FULL, REDUCED, MINIMAL | ML path, deadline met, score in [0,1] |
| TC-DET-08 | M4 Detector | Functional | 1 | FAILSAFE state | Rules path |
| TC-DET-09 | M4 Detector | Edge | 1 | Window already 1 s old (budget 100 ms) | Rules path, deadline missed |
| TC-DET-10 | M4 Detector | Regression | 1 | BUG-06: baseline with late window | ML path but miss is recorded |
| TC-DET-11 | M4 Detector | Negative | 1 | Unhealthy detector | Rules path |
| TC-DET-12 | M4 Detector | Functional | 1 | Offline accuracy of FULL | DR > 0.9, FAR < 0.15 |
| TC-DET-13 | M7 Explainer | Functional | 1 | Warm-up + SHAP top-5 for an alert | 5 real feature names |
| TC-DET-14 | M7 Explainer | Edge | 1 | 20 requests at 2/s limit | 2 accepted, 18 skipped |
| TC-INT-01 | Integration | Functional | 1 | Flood with critical attacker (4 s) | Every packet accounted; 0 critical held |
| TC-INT-02 | Integration | Functional | 1 | Same flood | Attacker restricted; critical alert_only |
| TC-INT-03 | Integration | Functional | 1 | No-IDS baseline | Nothing held, no detection |
| TC-INT-04 | Integration | Functional | 1 | Full-model baseline | Only FULL tier, 0 switches |
| TC-INT-05 | Integration | Functional | 1 | Run outputs | summary.json, latency file, 4 SQLite tables |
| TC-INT-06 | Integration | Functional | 1 | Benign-only traffic | FAR < 0.15, no benign packet held |
| TC-CLI-01 | CLI | Functional | 1 | --version | Exit 0, banner |
| TC-CLI-02 | CLI | Functional | 1 | synth -> train x2 -> benchmark -> explain -> simulate -> run-all -> report | All steps succeed; report built |
| TC-CLI-03 | CLI | Negative | 1 | train with missing data folder | FileNotFoundError |
| TC-CLI-04 | CLI | Negative | 1 | simulate before training | ModelLoadError with hint |
