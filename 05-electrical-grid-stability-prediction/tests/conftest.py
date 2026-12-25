"""Deterministic offline inputs used only by the tests."""

import numpy as np
import pandas as pd
import pytest

from src.data import GAMMA, POWER, TAU


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(137)
    X = pd.DataFrame(rng.uniform(0.5, 10, (100, 4)), columns=TAU)
    X[POWER] = rng.uniform(-2, -0.5, (100, 3))
    X[GAMMA] = rng.uniform(0.05, 1, (100, 4))
    return X


@pytest.fixture
def source(frame: pd.DataFrame) -> pd.DataFrame:
    table = pd.concat([frame] * 100, ignore_index=True)
    table["p1"] = -table[["p2", "p3", "p4"]].sum(axis=1)
    table["stab"] = table.tau1 - 5
    table["stabf"] = np.where(table.stab > 0, "unstable", "stable")
    return table
