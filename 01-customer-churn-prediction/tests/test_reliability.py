"""Regression checks for file handling, thresholds and uncertainty estimates."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from src import artifact, run_experiment
from src.config import ROOT
from src.data_loader import load_data
from src.evaluate import bootstrap_intervals, optimize_threshold
from src.predict import export_csv, main, read_batch, read_customer
from src.preprocessing import build_pipeline


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    """Train a temporary model without touching the user's saved experiment."""
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(artifact, "MODEL", path)
    x, y = load_data()
    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(x.head(250), y.head(250))
    artifact.save_model(pipeline, 0.36, "test", path)
    return path


@pytest.mark.parametrize("raw", [
    '{"tenure": 1, "tenure": 2}', '{"tenure": NaN}', '[]',
    '{"tenure": [1]}', '{"tenure": Infinity}',
])
def test_reject_invalid_json(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    with pytest.raises(ValueError):
        read_customer(path)


@pytest.mark.parametrize("raw", ["", "x,x\n1,2", "x,y\n1", "x,y\n0,1,2"])
def test_reject_ambiguous_csv(tmp_path, raw):
    path = tmp_path / "bad.csv"
    path.write_text(raw)
    with pytest.raises(ValueError):
        read_batch(path)


def test_safe_csv_output(tmp_path):
    path = tmp_path / "output.csv"
    with pytest.raises(ValueError, match="unsafe spreadsheet"):
        export_csv(pd.DataFrame({"customerID": [" =1+1"]}), path)
    assert not path.exists()
    export_csv(pd.DataFrame({"customerID": ["0012"]}), path)
    with pytest.raises(FileExistsError):
        export_csv(pd.DataFrame({"customerID": ["other"]}), path)
    assert read_batch(path).customerID.tolist() == ["0012"]


def test_integrity_checked_before_deserialization(local_model, monkeypatch):
    local_model.write_bytes(b"incomplete")

    def unexpected_load(_):
        pytest.fail("Read bad bytes")

    monkeypatch.setattr(artifact.joblib, "load", unexpected_load)
    with pytest.raises(ValueError, match="checksum mismatch"):
        artifact.load_model()


def test_missing_checksum_blocks_use(local_model):
    local_model.with_suffix(".sha256").unlink()
    with pytest.raises(FileNotFoundError, match="Missing model or checksum"):
        artifact.load_model()


def test_schema_drift_is_detected(local_model, monkeypatch):
    monkeypatch.setattr(artifact, "SCHEMA", {"features": ["changed"]})
    with pytest.raises(ValueError, match="schema changed"):
        artifact.load_model()


def test_failed_build_preserves_previous_run(tmp_path, monkeypatch):
    """Simulate an error after producing part of the next run."""
    results = tmp_path / "results"
    results.mkdir()
    original = results / "metrics.json"
    original.write_text("previous run")

    def fail_during_build(workspace):
        staged = workspace / "results"
        staged.mkdir()
        (staged / "metrics.json").write_text("incomplete")
        raise ValueError("Simulated plotting failure")

    monkeypatch.setattr(run_experiment, "ROOT", tmp_path)
    monkeypatch.setattr(run_experiment, "RESULTS", results)
    monkeypatch.setattr(run_experiment, "_build", fail_during_build)
    monkeypatch.setattr(run_experiment, "style", lambda: None)
    with pytest.raises(ValueError, match="Simulated plotting failure"):
        run_experiment.run()
    assert original.read_text() == "previous run"
    assert not list(tmp_path.glob(".churn-*"))


def test_locked_output_rolls_back_partial_publication(tmp_path, monkeypatch):
    workspace = tmp_path / "stage"
    results = tmp_path / "results"
    staged = workspace / "results"
    results.mkdir()
    staged.mkdir(parents=True)
    for name in ["a.csv", "b.csv", "c.csv"]:
        (staged / name).write_text("new")
    for name in ["a.csv", "c.csv"]:
        (results / name).write_text("original")

    original_replace = Path.replace

    def locked(source, target):
        if source == staged / "c.csv":
            raise PermissionError("file locked")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(run_experiment, "ROOT", tmp_path)
    with pytest.raises(PermissionError, match="locked"):
        run_experiment._publish(workspace)
    assert (results / "a.csv").read_text() == "original"
    assert not (results / "b.csv").exists()
    assert (results / "c.csv").read_text() == "original"


def test_cli_matches_single_and_batch(local_model, monkeypatch, capsys, tmp_path):
    examples = ROOT / "examples"
    args = ["predict", "--json", str(examples / "customer.json")]
    monkeypatch.setattr(sys, "argv", args)
    main()
    individual = json.loads(capsys.readouterr().out)[0]
    output = tmp_path / "predictions.csv"
    monkeypatch.setattr(sys, "argv", [
        "predict", "--csv", str(examples / "customers.csv"), "--output", str(output),
    ])
    main()
    batch = pd.read_csv(output)
    assert batch.customerID.tolist() == ["demo-01", "demo-02"]
    assert batch.probability.iloc[0] == pytest.approx(individual["probability"])
    assert batch.risk.iloc[0] == individual["risk"]


def test_all_cutoffs_match_reference():
    """Include ties on grid boundaries and thresholds with no flagged records."""
    y = np.array([0, 1, 1, 1, 0, 0])
    p = np.array([0.01, 0.36, 0.63, 0.36, 0.5, 0.05])
    cutoff, curve = optimize_threshold(y, p)
    assert len(curve) == 99
    for row in curve.itertuples():
        flags = p >= row.threshold
        reference = precision_recall_fscore_support(
            y, flags, average="binary", zero_division=0
        )
        np.testing.assert_allclose([row.precision, row.recall, row.f1], reference[:3])
        assert row.contacts == flags.sum() == row.true_positives + row.false_positives
        assert row.false_negatives == y.sum() - row.true_positives
    assert cutoff == curve.loc[curve.f1 == curve.f1.max(), "threshold"].min()


def test_bootstrap_is_repeatable_and_preserves_perfect_predictions():
    y = [0, 1, 1, 0, 1, 0]
    p = [0.2, 0.8, 0.1, 0.4, 0.7, 0.5]
    first = bootstrap_intervals(y, p, 0.36, repeats=20)
    assert first == bootstrap_intervals(y, p, 0.36, repeats=20)
    perfect = bootstrap_intervals(y, y, 0.5, repeats=10)
    assert all(pair == [1, 1] for pair in perfect["limits_95"].values())


@pytest.mark.parametrize("y,p", [
    ([0, 0], [0, 0]), ([1, 0], [0]), ([1, 0], [0, np.nan]),
])
def test_reject_invalid_pairs(y, p):
    with pytest.raises(ValueError):
        optimize_threshold(y, p)
