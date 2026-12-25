import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import predict as predict_cli
from src import train as train_cli
from src.artifact import load_trusted, save
from src.data import FEATURES, LABELS, folds, read_csv
from src.fetch import ROOT
from src.modeling import candidates, compare, pipeline, probabilities, scores, select
from src.predict import predict, single
from src.train import experiment


def test_metric_definitions_and_boundary():
    # Three positives, one missed. A score exactly at the threshold is positive.
    y = pd.Series([0, 1, 1, 0, 1])
    result = scores(y, np.array([0.2, 0.5, 0.9, 0.8, 0.3]))
    assert result["confusion_matrix"] == [[1, 1], [1, 2]]
    assert result["miss_rate"] == pytest.approx(1 / 3)
    assert result["false_alarm_rate"] == 0.5
    assert result["accuracy"] == 0.6
    assert result["balanced_accuracy"] == pytest.approx(7 / 12)
    assert result["precision"] == result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["roc_auc"] == pytest.approx(4 / 6)
    assert result["average_precision"] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


def test_selection():
    def candidate(f1, recall):
        return {"validation": {"f1": {"mean": f1}, "recall": {"mean": recall}}}

    assert select({"a": candidate(0.8, 1), "b": candidate(0.9, 0.8),
                   "c": candidate(0.9, 0.9)}) == "c"


def test_comparison_repeatability(frame, monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    y = frame.g2.gt(0.5).astype(int)
    models = candidates()
    assert all(isinstance(model, Pipeline) for model in models.values())
    subset = {k: models[k] for k in ["Logistic regression", "HGB 15 + summaries"]}
    subset["HGB 15 + summaries"].set_params(model__max_iter=5)
    first, second = [compare(subset, frame, y, folds(frame, y)) for _ in range(2)]
    for key in subset:
        assert first[key]["validation"]["f1"] == second[key]["validation"]["f1"]
        assert not hasattr(subset[key]["model"], "classes_")


def test_mapping_with_reversed_classes(frame):
    class Reversed:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.5, 0.5], [0.2, 0.8]])

    bundle = {"pipeline": Reversed(), "labels": LABELS, "threshold": 0.5}
    assert predict(frame.head(2), bundle).label.tolist() == ["unstable", "stable"]


@pytest.mark.parametrize("text", ['[]', '{"a":1,"a":2}', '{"tau1":true}', 'invalid', '{"p1":null}'])
def test_invalid_json(text):
    with pytest.raises(ValueError):
        single(text)


def test_reload_and_prediction_modes(frame, tmp_path):
    model = pipeline(LogisticRegression(), summaries=True).fit(frame, frame.g1.gt(0.5).astype(int))
    path = tmp_path / "grid.joblib"
    with pytest.raises(ValueError, match="missing"):
        load_trusted(path)
    save(model, path)
    bundle = load_trusted(path)
    assert bundle["features"] == FEATURES and bundle["labels"] == ("stable", "unstable")
    assert "scikit-learn" in bundle["versions"]
    np.testing.assert_array_equal(probabilities(model, frame), probabilities(bundle["pipeline"], frame))
    one = single((ROOT / "examples" / "single.json").read_text())
    batch = read_csv((ROOT / "examples" / "grid.csv").read_bytes())
    pd.testing.assert_frame_equal(predict(one, bundle), predict(batch, bundle).head(1))
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        load_trusted(path)


def test_end_to_end(frame, tmp_path, monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    models = candidates()
    models["Random forest"].set_params(model__n_estimators=3)
    for key in models:
        if key.startswith("HGB"):
            models[key].set_params(model__max_iter=4)
    y = frame.tau3.gt(5).astype(int)
    report = experiment(frame, y, {"rows": len(y)}, models, tmp_path)
    assert report["reload_parity"]
    assert report["fold_sizes"] == [16] * 5
    saved = json.loads((tmp_path / "results" / "metrics.json").read_text())
    assert saved["test"] == report["test"]
    assert np.sum(saved["test"]["confusion_matrix"]) == 20
    assert len(list((tmp_path / "results" / "figures").glob("*.png"))) == 7
    assert set(report["importance"]) == set(FEATURES)
    assert load_trusted(tmp_path / "models" / "grid.joblib")["threshold"] == 0.5


def test_explicit_csv_cli(source, tmp_path, monkeypatch, capsys):
    path = tmp_path / "local.csv"
    source.to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["src.train", "--csv", str(path)])

    def check_inputs(X, y, audit, models, root):
        assert len(X) == len(y) == audit["rows"] == 10_000
        assert audit["duplicate_groups"] == 100
        assert list(X) == FEATURES
        return {"test": {"checked_inputs": True}}

    monkeypatch.setattr(train_cli, "experiment", check_inputs)
    train_cli.main()
    assert json.loads(capsys.readouterr().out)["checked_inputs"]


def test_malformed_batch_cli(frame, tmp_path, monkeypatch, capsys):
    path = tmp_path / "bad.csv"
    frame.assign(stab=1).to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["src.predict", "--batch", str(path)])
    monkeypatch.setattr(predict_cli, "load_trusted", lambda: {})
    with pytest.raises(SystemExit) as exc:
        predict_cli.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "unexpected fields ['stab']" in error and "Traceback" not in error
