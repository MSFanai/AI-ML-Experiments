"""Validate the snapshot, malformed inputs and feature transformation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import DATA, FEATURES, ROOT
from src.data_loader import load_data, split_data, validate_features
from src.preprocessing import build_pipeline


def test_snapshot_and_split():
    x, y = load_data()
    assert x.shape == (7043, 19)
    assert list(x) == FEATURES
    assert "customerID" not in x and "Churn" not in x
    assert y.value_counts().to_dict() == {0: 5174, 1: 1869}
    assert pd.api.types.is_numeric_dtype(x.TotalCharges)
    assert x.isna().sum().sum() == x.TotalCharges.isna().sum() == 11
    assert x.loc[x.TotalCharges.isna(), "tenure"].eq(0).all()
    train, test, labels, truth = split_data(x, y)
    assert train.index.intersection(test.index).empty
    assert (len(train), len(test), labels.sum(), truth.sum()) == (5634, 1409, 1495, 374)
    assert train.index.equals(split_data(x, y)[0].index)


@pytest.mark.parametrize("problem", ["schema", "duplicate", "padded_id", "target"])
def test_bad_snapshot(tmp_path, problem):
    raw = pd.read_csv(DATA)
    if problem == "schema":
        raw = raw.rename(columns={"gender": "wrong"})
    elif problem == "duplicate":
        raw.loc[1, "customerID"] = raw.loc[0, "customerID"]
    elif problem == "padded_id":
        raw.loc[1, "customerID"] = " " + raw.loc[0, "customerID"]
    else:
        raw.loc[0, "Churn"] = "Maybe"
    path = tmp_path / "invalid.csv"
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_data(path)


@pytest.mark.parametrize("field,value", [
    ("MonthlyCharges", -5), ("MonthlyCharges", True), ("tenure", 1.5),
    ("TotalCharges", "bad"), ("TotalCharges", np.inf), ("TotalCharges", " "),
    ("Contract", "weekly"), ("SeniorCitizen", 2), ("Churn", "Yes"),
    ("TechSupport", "No internet service"), ("MultipleLines", "No phone service"),
    ("customerID", True), ("customerID", np.inf), ("customerID", "bad\nrow"),
    ("customerID", None), ("customerID", "  "),
])
def test_invalid_customer(field, value):
    frame = pd.read_csv(ROOT / "examples" / "customers.csv").head(1)
    frame[field] = value
    with pytest.raises(ValueError, match=field):
        validate_features(frame)


def test_feature_contract():
    frame = pd.read_csv(ROOT / "examples" / "customers.csv").head(1)
    with pytest.raises(ValueError, match="Partner"):
        validate_features(frame.drop(columns="Partner"))
    frame["tenure"], frame["TotalCharges"] = 0, "  "
    assert validate_features(frame).TotalCharges.isna().all()


def test_transform_and_resampling_are_training_only():
    x, y = load_data()
    train, test, labels, _ = split_data(x, y)
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), oversample=True)
    pipeline.fit(train, labels)
    numeric = pipeline[0].named_transformers_["continuous"]
    imputed = numeric[0].transform(train.iloc[:, :3])
    assert imputed.loc[train.TotalCharges.isna(), "TotalCharges"].eq(0).all()
    assert numeric[1].mean_[0] == pytest.approx(train.tenure.mean())
    assert numeric[1].mean_[0] != pytest.approx(x.tenure.mean())
    assert len(pipeline[1].sample_indices_) == 2 * labels.value_counts().max()
    assert max(pipeline[1].sample_indices_) < len(train)
    altered = test.copy()
    altered["Contract"] = "unseen"
    transformed = pipeline[0].transform(altered)
    assert transformed.shape == (len(test), 47)
    assert np.isfinite(transformed).all().all()
    assert not transformed.filter(like="Contract").to_numpy().any()
    assert "log__tenure" in transformed
    assert len(pipeline.predict_proba(test)) == len(test)
