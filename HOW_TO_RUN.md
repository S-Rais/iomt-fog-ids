# How to run the IoMT Fog-Node IDS (Windows)

## One-time setup
1. Install **Python 3.10, 3.11 or 3.12** from python.org (tick "Add python.exe to PATH").
2. Unzip this folder, e.g. to `Desktop\iomt-fog-ids`.
3. Open **Command Prompt** and go into the folder:
       cd "%USERPROFILE%\OneDrive\Desktop\iomt-fog-ids"
4. Create and turn on a virtual environment:
       python -m venv .venv
       .venv\Scripts\activate
   (You will see `(.venv)` at the start of the line.)
5. Install the project (5–10 minutes the first time):
       pip install -e ".[dev]"

## Every time you open a new terminal
       cd "%USERPROFILE%\OneDrive\Desktop\iomt-fog-ids"
       .venv\Scripts\activate

## Run everything (about 10 minutes)
       python -m iomt_ids demo
Creates practice data -> trains the models -> runs scenarios S1-S6 in 3 modes -> builds the report.
Then open: `reports\report.html`

## Run step by step (for the demo / viva)
       python -m iomt_ids synth
       python -m iomt_ids train --dataset ciciomt --data data/synthetic/ciciomt2024
       python -m iomt_ids train --dataset iomtind --data data/synthetic/iomtind2026/original_data_iot.csv
       python -m iomt_ids benchmark --models models/ciciomt
       python -m iomt_ids simulate --scenario S6 --mode tiered --duration 30
       python -m iomt_ids simulate --scenario S6 --mode full --duration 30
       python -m iomt_ids explain --record 12 --tier REDUCED
       python -m iomt_ids run-all --duration 30
       python -m iomt_ids report
       pytest

| Command | What it shows |
|---|---|
| synth | makes practice data with the real datasets' columns |
| train | builds FULL / REDUCED / MINIMAL models + FAILSAFE rules |
| benchmark | accuracy, speed and size of each model level |
| simulate S6 tiered vs full | the overload test: my system stays on time, the single model falls behind |
| explain | SHAP: which features caused an alert |
| run-all + report | all 18 runs and the HTML report |
| pytest | 97 tests, all should pass |

## Common problems
- `'iomt-ids' is not recognized` -> use `python -m iomt_ids ...` instead.
- `python is not recognized` -> reinstall Python with "Add to PATH" ticked, or use `py` instead of `python`.
- `cannot be loaded because running scripts is disabled` (PowerShell) -> use Command Prompt, or run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- `No module named iomt_ids` -> you forgot `.venv\Scripts\activate` or step 5.
- Numbers differ slightly from the report each run -> normal (timing depends on the laptop).
  Ready-made results are in `docs\sample_results\report.html`.
