"""TC-DAT: loaders, cleaning, leakage-safe split and preprocessing."""
import numpy as np
import pandas as pd
import pytest

from iomt_ids.data.ciciomt import FEATURES_44, load_ciciomt, normalise_columns
from iomt_ids.data.iomtind import FEATURES as IND_FEATURES, load_iomtind
from iomt_ids.data.prep import Preprocessor, clean, split
from iomt_ids.data.synthetic import make_ciciomt, make_iomtind


def test_tc_dat_01_44_features():
    assert len(FEATURES_44) == 44 and len(set(FEATURES_44)) == 44


def test_tc_dat_02_column_aliases_normalised():
    df = pd.DataFrame(columns=["Header-Length", "Magnitude", " Rate ", "extra"])
    out = normalise_columns(df)
    assert {"Header_Length", "Magnitue", "Rate", "extra"} <= set(out.columns)


def test_tc_dat_03_loader_reads_official_layout(tmp_path):
    make_ciciomt(tmp_path, rows=1200, test_rows=400, seed=1)
    df = load_ciciomt(tmp_path, split="train")
    assert set(df["label"]) == {"BENIGN", "DOS", "DDOS", "SPOOFING", "RECON", "MQTT"}
    assert all("train" in f for f in df["source_file"])


def test_tc_dat_04_missing_folder_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ciciomt(tmp_path / "absent")
    (tmp_path / "x").mkdir()
    pd.DataFrame({"Rate": [1.0]}).to_csv(tmp_path / "x" / "Benign_train.pcap.csv", index=False)
    with pytest.raises(ValueError, match="Missing CICIoMT2024 feature columns"):
        load_ciciomt(tmp_path / "x")


def test_tc_dat_05_iomtind_excludes_leaky_columns(tmp_path):
    make_iomtind(tmp_path / "d.csv", rows=800)
    df = load_iomtind(tmp_path / "d.csv")
    assert "Timestamp" not in df.columns and "Device_Type" not in df.columns
    assert set(IND_FEATURES) <= set(df.columns)
    assert set(df["label"]) == {"BENIGN", "DOS", "MITM", "BOTNET"}


def test_tc_dat_06_clean_drops_nan_inf_duplicates():
    df = pd.DataFrame({"a": [1.0, np.nan, np.inf, 2.0, 2.0], "label": ["BENIGN"] * 5})
    out, rep = clean(df, ["a"])
    assert len(out) == 2 and rep["rows_nan_inf_dropped"] == 2 and rep["rows_duplicate_dropped"] == 1


def test_tc_dat_07_split_is_stratified_and_disjoint():
    df = pd.DataFrame({"a": np.arange(1000.0), "label": ["BENIGN"] * 700 + ["DOS"] * 300})
    tr, va, te = split(df, seed=0)
    assert len(tr) + len(va) + len(te) == 1000
    assert not set(tr["a"]) & set(te["a"]) and not set(va["a"]) & set(te["a"])
    for part in (tr, va, te):
        assert abs((part["label"] == "DOS").mean() - 0.3) < 0.02


def test_tc_dat_08_preprocessor_uses_training_stats_only():
    train = pd.DataFrame({"a": np.linspace(0, 10, 101), "b": np.ones(101)})
    pre = Preprocessor().fit(train)
    assert pre.mean[0] == pytest.approx(5.0, abs=0.1)
    big = pre.transform(np.array([1e9, 1.0]))          # unseen extreme value is clipped
    assert np.isfinite(big).all() and big[0, 0] < 2.0
    assert pre.std[1] == 1.0                            # constant column: no division by zero


def test_tc_dat_09_preprocessor_subset_and_bad_input():
    pre = Preprocessor().fit(pd.DataFrame({"a": [0.0, 1, 2], "b": [5.0, 6, 7]}))
    assert pre.transform(np.array([6.0]), ["b"]).shape == (1, 1)
    assert np.isfinite(pre.transform(np.array([np.nan, np.inf]))).all()
    with pytest.raises(KeyError):
        pre.transform(np.array([1.0]), ["zzz"])
