import numpy as np
import pytest

from src.artifacts import load, save
from src.config import TASKS
from src.data import validate
from src.evaluate import metrics, overlap
from src.predict import predict, predict_one
from src.routing import accepted, select_threshold
from src.train import choose, compare


def test_selection_and_reproducibility(tickets):
    frame, _ = validate(tickets)
    rows = compare(frame)
    again = compare(frame)
    assert [row["folds"] for row in rows] == [row["folds"] for row in again]
    for task in TASKS:
        best = choose(rows, task)
        assert best["mean"] > 0.95
        assert best["mean"] == max(r["mean"] for r in rows if r["task"] == task)
        assert best["mean"] > next(r["mean"] for r in rows if r["model"] == "Dummy"
                                   and r["task"] == task)


def test_fitted_predictions(bundle):
    rows = predict(["please cancel my order", "please recover my password"], bundle)
    assert [r["category"] for r in rows] == ["ORDER", "ACCOUNT"]
    assert [r["intent"] for r in rows] == ["cancel_order", "recover_password"]
    assert all(0 <= row["intent_confidence"] <= 1 for row in rows)


def test_persistence_and_damage(tmp_path, bundle):
    save(*bundle, directory=tmp_path)
    restored = load(tmp_path)
    assert predict_one("track my order", bundle) == predict_one("track my order", restored)
    (tmp_path / "pipelines.joblib").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path)


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.train"):
        load(tmp_path)


def test_review_policy(tickets):
    truth = tickets.iloc[:4]
    output = {"category": truth.category.to_numpy(), "intent": truth.intent.to_numpy(copy=True),
              "consistent": np.array([True, True, False, True]),
              "confidence": np.array([0.6, 0.61, 0.99, 0.9])}
    output["intent"][0] = "track_order"
    stats = select_threshold(output, truth)
    assert stats["threshold"] == 0.61
    assert accepted(output, stats["threshold"]).tolist() == [False, True, False, True]
    output["consistent"][:] = False
    assert select_threshold(output, truth)["accepted"] == 0


def test_manual_routes(bundle):
    models, info = bundle
    low = dict(info, review_validation={"threshold": 1.01})
    row = predict_one("cancel my order", (models, low))
    assert row["manual_review"] and row["reason"] == "low confidence"
    conflicting = dict(info, intent_to_category={"cancel_order": "ACCOUNT"})
    row = predict_one("cancel my order", (models, conflicting))
    assert row["route"] == "Manual review" and row["reason"] == "inconsistent labels"


def test_metrics_and_similarity(tickets):
    result = metrics(["A", "A", "B"], ["A", "B", "B"])
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["balanced_accuracy"] == 0.75
    assert result["confusion"] == [[1, 1], [0, 1]]
    assert np.allclose(overlap(tickets, tickets.iloc[:2]), 1)
