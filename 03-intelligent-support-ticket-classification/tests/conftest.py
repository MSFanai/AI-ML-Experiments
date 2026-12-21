"""Small synthetic fixtures for offline tests only."""

from itertools import product
from string import ascii_lowercase

import pandas as pd
import pytest

from src.config import TASKS
from src.data import mapping, partitions, validate
from src.train import fit_model


@pytest.fixture(scope="session")
def tickets():
    rows = []
    topics = [
        ("ORDER", "cancel_order", "cancel my order"),
        ("ORDER", "track_order", "track my order"),
        ("REFUND", "get_refund", "request a refund"),
        ("ACCOUNT", "recover_password", "recover my password"),
    ]
    for (category, intent, text), suffix in product(topics, ascii_lowercase):
        rows.append(dict(flags="A", category=category, intent=intent, response="hidden",
                         instruction=f"please {text} variant{suffix}"))
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def bundle(tickets):
    frame, _ = validate(tickets)
    parts = partitions(frame)
    models = {
        task: fit_model(dict(task=task, features="word", model="Linear SVM C=1"),
                        parts["train"], parts["calibration"]) for task in TASKS
    }
    return models, {"intent_to_category": mapping(frame), "review_validation": {"threshold": 0.5}}
