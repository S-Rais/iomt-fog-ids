"""Shared fixtures. A tiny model set is trained once per test session (~15 s)."""
from __future__ import annotations

from pathlib import Path

import pytest

from iomt_ids.config import load_config


@pytest.fixture()
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory) -> Path:
    """Synthetic data -> trained ciciomt model set in a temp folder."""
    from iomt_ids.data.ciciomt import FEATURES_44, load_ciciomt
    from iomt_ids.data.synthetic import make_ciciomt
    from iomt_ids.labels import PRIMARY_CLASSES
    from iomt_ids.train import train_model_set

    root = tmp_path_factory.mktemp("tiny")
    make_ciciomt(root / "data", rows=6000, test_rows=1500, seed=3)
    df = load_ciciomt(root / "data")
    out = root / "models" / "ciciomt"
    train_model_set(df, FEATURES_44, PRIMARY_CLASSES, out, load_config(), "ciciomt", True, seed=1)
    return out


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture()
def clock():
    return FakeClock(1000.0)
