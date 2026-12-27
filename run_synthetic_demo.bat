@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
  call .venv\Scripts\activate
  echo Installing packages, please wait...
  pip install -e ".[dev]"
) else (
  call .venv\Scripts\activate
)
python -m iomt_ids demo
start "" reports\report.html
pause
