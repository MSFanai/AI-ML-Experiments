"""Check metric definitions, leakage protection, selection and scoring."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import artifact, train
from src.config import FEATURES, ROOT
from src.data_loader import load_data, split_data
from src.evaluate import classify, fit_score, metrics, optimize_threshold
from src.preprocessing import build_pipeline
from src.run_experiment import evaluate_finalists, profile_sensitivity


def test_known_metrics():
    result = metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    keys = ["accuracy", "balanced_accuracy", "recall", "precision", "specificity", "f1"]
    for key in keys:
        assert result[key] == 0.5
    assert result["roc_auc"] == 0.75
    assert result["mcc"] == 0
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["pr_auc"] == pytest.approx(19 / 24)
    assert result["fp"] == result["fn"] == 1


def test_cutoffs_and_tiers():
    pred = artifact.decisions(np.array([0.19, 0.20, 0.40, 0.41]), 0.4)
    assert pred.risk.tolist() == ["low", "medium", "high", "high"]
    assert pred.prediction.tolist() == [0, 0, 1, 1]
    for p, t in [([np.nan], 0.5), ([0.5], -0.1), ([1.1], 0.8)]:
        with pytest.raises(ValueError):
            classify(p, t)
    cutoff, curve = optimize_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert cutoff == 0.21 and curve.f1.max() == 1


@pytest.mark.parametrize("y", [[0, 0], [1, 1], [0, 2], [0]])
def test_metrics_reject_undefined_or_mismatched_inputs(y):
    with pytest.raises(ValueError, match="both classes"):
        metrics(y, [0.1, 0.9])


def test_fit_rejects_overlapping_or_misaligned_rows():
    x, y = load_data()
    model = build_pipeline(LogisticRegression())
    with pytest.raises(ValueError, match="overlap"):
        fit_score(model, x.head(20), y.head(20), x.head(5), y.head(5))
    with pytest.raises(ValueError, match="aligned"):
        fit_score(model, x.head(20), y.head(20)[::-1], x.tail(5), y.tail(5))
    assert not hasattr(model[0], "transformers_")


def test_profile_check_uses_all_fields_and_preserves_primary_scores():
    train_rows = pd.DataFrame({"a": [1, 2], "b": [1, 2]})
    test_rows = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 1]})
    truth = pd.Series([1, 0, 1], index=[8, 9, 12])
    scores = np.array([0.1, 0.2, 0.8])
    result = profile_sensitivity(train_rows, test_rows, truth, scores, 0.5)
    assert result["matching_holdout_rows"] == 1
    assert result["unmatched_metrics"]["f1"] == 1
    assert metrics(truth, scores)["fn"] == 1


def test_exact_validation_ties_are_reproducible():
    rows = pd.DataFrame({
        "model": ["same", "same"], "candidate": ["A", "B"], "fold": 1,
        "roc_auc": 0.8, "average_precision": 0.6, "recall": 0.7, "f1": 0.6,
        "train_seconds": [1.0, 2.0], "inference_seconds": [0.01, 0.02],
    })
    winner = train.rank_candidates(rows).iloc[0].candidate
    rows["train_seconds"] = [3.0, 1.0]
    assert train.rank_candidates(rows.iloc[::-1]).iloc[0].candidate == winner


def test_svm_selection_does_not_add_second_sigmoid(monkeypatch):
    x, _, y, _ = split_data(*load_data())
    key = ("Linear SVM", "C=0.01")
    model = train.candidates()[key]

    def unexpected_second_sigmoid(_):
        pytest.fail("Already calibrated SVM wrapped in another calibrator")

    monkeypatch.setattr(train, "calibrated", unexpected_second_sigmoid)
    result = train.select(x.head(350), y.head(350), {key: model})
    assert result.calibration["already_calibrated"]
    assert not result.calibration["use_sigmoid"]


def test_out_of_fold_isolation(monkeypatch):
    x, test, y, _ = split_data(*load_data())
    seen = []
    real_fit = train.fit_score

    def audited_fit(model, a, b, valid, truth):
        assert a.index.intersection(valid.index).empty
        assert a.index.intersection(test.index).empty
        assert valid.index.intersection(test.index).empty
        seen.extend(valid.index)
        p, scores = real_fit(model, a, b, valid, truth)
        scaler = model[0].named_transformers_["continuous"][1]
        assert scaler.mean_[0] == pytest.approx(a.tenure.mean())
        return p, scores

    monkeypatch.setattr(train, "fit_score", audited_fit)
    oof, rows = train.cross_validate(build_pipeline(LogisticRegression(max_iter=1000)),
                                     x.head(500), y.head(500))
    assert sorted(seen) == sorted(x.head(500).index)
    assert len(rows) == 5 and np.isfinite(oof).all()


def test_end_to_end(tmp_path, monkeypatch):
    x, test, y, truth = split_data(*load_data())
    x, y = x.head(600), y.head(600)
    models = train.candidates()
    assert len(set(name for name, _ in models)) == 8
    keys = [("Dummy", "prior"), ("Logistic regression", "C=1")]
    subset = {key: models[key] for key in keys}
    selection = train.select(x, y, subset)
    assert selection.winner == selection.summary.iloc[0].model
    scores = selection.summary.roc_auc_mean
    assert scores.iloc[0] == scores.max()
    table, probs = evaluate_finalists(selection, x, y, test.head(80), truth.head(80))
    assert len(table) == 2 and len(selection.details) == 10
    path = tmp_path / "smoke.joblib"
    monkeypatch.setattr(artifact, "MODEL", path)
    name = selection.winner
    artifact.save_model(selection.finalists[name], selection.threshold, name, path)
    bundle = artifact.load_model()
    assert bundle["schema"]["features"] == FEATURES
    assert bundle["threshold"] == selection.threshold
    scored = artifact.predict(test.head(80), bundle)
    np.testing.assert_allclose(scored.probability, probs[name])
    np.testing.assert_array_equal(scored.prediction, probs[name] >= selection.threshold)
    record = json.loads((ROOT / "examples/customer.json").read_text())
    single = artifact.predict(pd.DataFrame([record]), bundle)
    batch = artifact.predict(pd.read_csv(ROOT / "examples/customers.csv"), bundle)
    assert single.iloc[0].customerID == batch.iloc[0].customerID
    assert single.iloc[0].probability == pytest.approx(batch.iloc[0].probability)
