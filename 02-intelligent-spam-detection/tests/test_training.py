import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.artifact import load, save
from src.data_loader import normalize
from src.evaluate import evaluate, infer
from src.train import compare, folds, split


def test_comparison_fits_features_only_on_fold_training_rows(frame, monkeypatch):
    observed = []
    fit_transform = Pipeline.fit_transform

    def record_fit(self, documents, *args, **kwargs):
        observed.append(tuple(documents.index))
        return fit_transform(self, documents, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit_transform", record_fit)
    train, test = split(frame)
    compare(train)
    expected = [
        tuple(train.index[fit]) for fit, _ in folds(train) for _kind in range(2)
    ]
    assert observed == expected
    assert all(set(test.index).isdisjoint(indices) for indices in observed)


def test_stratified_partitions(frame):
    train, test = split(frame)
    assert test.index.equals(split(frame)[1].index)
    assert test.label.value_counts().to_dict() == {"ham": 8, "spam": 4}
    known = set(test.message.map(normalize))
    assert known.isdisjoint(train.message.map(normalize))
    valid_rows = []
    for fit, valid in folds(train):
        valid_rows.extend(valid)
        assert set(train.message.iloc[fit]).isdisjoint(train.message.iloc[valid])
        assert train.label.iloc[valid].nunique() == 2
    assert sorted(valid_rows) == list(range(len(train)))
    duplicate = frame.iloc[[0]].copy()
    duplicate["message"] = " LUNCH at HOME 0"
    with pytest.raises(ValueError, match="Deduplicate"):
        split(pd.concat([frame, duplicate]))


def test_comparison_is_reproducible(frame):
    ranking, scores = compare(frame)
    assert len(ranking) == 25
    assert len(scores) == 125
    assert ranking.f1.is_monotonic_decreasing
    assert ranking.loc[ranking.model == "Dummy", "f1"].item() == 0
    pd.testing.assert_frame_equal(scores, compare(frame)[1])


def test_persistence_and_integrity(tmp_path, model):
    path = tmp_path / "spam.joblib"
    with pytest.raises(ValueError, match="Missing"):
        load(path)
    save(*model, {"dataset": "synthetic"}, path)
    texts = ["lunch at home", "free cash"]
    expected = infer(*model, texts)
    actual = infer(*load(path), texts)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(actual[0], model[0].predict(texts))
    assert 0 <= actual[1][0] < actual[1][1] <= 1
    path.write_bytes(b"broken model")
    with pytest.raises(ValueError, match="checksum"):
        load(path)


def test_error_analysis(model):
    test = pd.DataFrame(
        {"message": ["lunch at home", "win free cash now!"], "label": ["spam", "ham"]}
    )
    report, errors, _ = evaluate(*model, test)
    assert report["confusion"] == [[0, 1], [1, 0]]
    assert errors.loc["ham", "with_exclamation"] == 1
    assert "message" not in errors
