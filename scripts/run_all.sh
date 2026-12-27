#!/usr/bin/env bash
# Full Phase-1 pipeline on synthetic stand-in data. Usage: bash scripts/run_all.sh [duration_s]
set -euo pipefail
DUR="${1:-30}"
iomt-ids synth
iomt-ids train --dataset ciciomt --data data/synthetic/ciciomt2024
iomt-ids train --dataset iomtind --data data/synthetic/iomtind2026/original_data_iot.csv
iomt-ids run-all --duration "$DUR"
iomt-ids report
pytest -q
echo "Open reports/report.html"
