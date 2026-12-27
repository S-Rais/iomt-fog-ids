"""TC-CLI: end-to-end through the command line (synth -> train -> simulate -> report). Marked slow."""
import json
import os

import pytest

from iomt_ids.cli import main

pytestmark = pytest.mark.slow


@pytest.fixture()
def workdir(tmp_path):
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


def test_tc_cli_01_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "IoMT Fog-Node IDS" in capsys.readouterr().out


def test_tc_cli_02_pipeline_end_to_end(workdir, capsys):
    main(["synth", "--rows", "6000", "--test-rows", "1500", "--ind-rows", "2000"])
    main(["train", "--dataset", "ciciomt", "--data", "data/synthetic/ciciomt2024"])
    main(["train", "--dataset", "iomtind", "--data", "data/synthetic/iomtind2026/original_data_iot.csv"])
    out = capsys.readouterr().out
    assert "(SYNTHETIC)" in out and "FAILSAFE" in out
    meta = json.loads((workdir / "models/ciciomt/metadata.json").read_text())
    assert meta["synthetic"] is True and len(meta["tier_features"]["REDUCED"]) == 15

    main(["benchmark", "--models", "models/ciciomt"])
    main(["explain", "--models", "models/ciciomt", "--record", "3", "--tier", "REDUCED"])
    main(["simulate", "--scenario", "S2", "--mode", "tiered", "--duration", "3"])
    main(["run-all", "--scenarios", "S1,S5", "--modes", "tiered,noids", "--duration", "2"])
    main(["report"])
    out = capsys.readouterr().out
    assert "SHAP (toward class)" in out and "S2 | mode=tiered" in out
    html = (workdir / "reports/report.html").read_text()
    assert "SYNTHETIC" in html and "Scenario comparison" in html
    assert (workdir / "reports/runs/S5_tiered/summary.json").exists()


def test_tc_cli_03_train_without_data_fails_cleanly(workdir):
    with pytest.raises(FileNotFoundError):
        main(["train", "--dataset", "ciciomt", "--data", "does/not/exist"])


def test_tc_cli_04_simulate_without_models_fails_cleanly(workdir):
    from iomt_ids.m4_detector import ModelLoadError
    with pytest.raises(ModelLoadError, match="Run `iomt-ids train` first"):
        main(["simulate", "--scenario", "S2", "--duration", "1"])
