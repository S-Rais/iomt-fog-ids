.PHONY: install synth train benchmark test test-fast run-all report demo docker clean

install:
	pip install -e ".[dev]"

synth:
	iomt-ids synth

train:
	iomt-ids train --dataset ciciomt --data data/synthetic/ciciomt2024
	iomt-ids train --dataset iomtind --data data/synthetic/iomtind2026/original_data_iot.csv

train-real:
	iomt-ids train --dataset ciciomt --data data/ciciomt2024 --max-rows-per-file 20000
	iomt-ids train --dataset iomtind --data data/iomtind2026

benchmark:
	iomt-ids benchmark --models models/ciciomt

test:
	pytest

test-fast:
	pytest -m "not slow"

run-all:
	iomt-ids run-all --duration 30

report:
	iomt-ids report

demo:
	iomt-ids demo

docker:
	docker compose run --rm gateway iomt-ids demo --duration 20

clean:
	rm -rf models/* reports/runs reports/figures reports/*.html reports/*.json data/synthetic
