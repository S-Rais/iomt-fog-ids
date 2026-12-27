@echo off
REM SAFE demo on the real CICIoMT2024 models. Does NOT retrain and does NOT overwrite reports/runs.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo .venv not found. Run run_synthetic_demo.bat once or follow HOW_TO_RUN.md to install.
  pause & exit /b
)
call .venv\Scripts\activate.bat
echo.
echo ===== STEP 1/5  Models trained on real CICIoMT2024 (FULL / REDUCED / MINIMAL / FAILSAFE) =====
python -m iomt_ids benchmark --models models/ciciomt
pause
echo.
echo ===== STEP 2/5  Live overload test S6 with the TIERED detector (30 s) =====
python -m iomt_ids simulate --scenario S6 --mode tiered --duration 30 --out reports/live
pause
echo.
echo ===== STEP 3/5  Same overload with a SINGLE FULL model (watch the lag) =====
python -m iomt_ids simulate --scenario S6 --mode full --duration 30 --out reports/live
pause
echo.
echo ===== STEP 4/5  SHAP explanation of one test record =====
python -m iomt_ids explain --models models/ciciomt --record 5
pause
echo.
echo ===== STEP 5/5  Opening the SENTINEL-FOG dashboard =====
python scripts\build_dashboard_data.py
start "" "dashboard\index.html"
pause
