"""Small synthetic messages keep unit tests independent of the download."""

import pandas as pd
import pytest

from src.evaluate import calibrate
from src.train import fit_winner


@pytest.fixture(scope="session")
def frame():
    return pd.DataFrame(
        {
            "message": [f"lunch at home {i}" for i in range(40)]
            + [f"win free cash now! {i}" for i in range(20)],
            "label": ["ham"] * 40 + ["spam"] * 20,
        }
    )


@pytest.fixture(scope="session")
def model(frame):
    config = {
        "model": "Logistic regression / C=1 / balanced",
        "features": "words+chars",
    }
    pipeline, _ = fit_winner(frame, config)
    return pipeline, calibrate(pipeline, frame)
