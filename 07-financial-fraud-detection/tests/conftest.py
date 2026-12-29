import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(400, 29)), columns=FEATURES)
    df["Amount"] = df.Amount.abs() * 100
    df.insert(0, "Time", np.arange(len(df)) // 3)
    df["Class"] = (df.index % 7 == 0).astype("int8")
    df["V1"] += 3 * df["Class"]
    return df
