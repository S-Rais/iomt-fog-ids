@echo off
REM Build dashboard data from the recorded runs and open the SENTINEL-FOG dashboard
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% scripts\build_dashboard_data.py
start "" "dashboard\index.html"
