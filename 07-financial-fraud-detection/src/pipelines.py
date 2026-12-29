"""Build a fresh estimator for every candidate and fold."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import FEATURES, GRID, SEED


def settings(name):
    family, params = GRID[name]
    defaults = {
        "dummy": {},
        "logit": dict(max_iter=1000, solver="lbfgs"),
        "forest": dict(n_estimators=100, max_samples=0.7, n_jobs=2),
        "boost": dict(early_stopping=False, learning_rate=0.08, max_iter=100),
    }
    return {"family": family, "parameters": dict(random_state=SEED, **defaults[family], **params)}


def build(name):
    spec = settings(name)
    family = spec["family"]
    estimator = {"dummy": DummyClassifier, "logit": LogisticRegression,
                 "forest": RandomForestClassifier, "boost": HistGradientBoostingClassifier}
    steps = []
    if family == "logit":
        transform = ColumnTransformer([
            ("components", "passthrough", FEATURES[:-1]),
            ("amount", FunctionTransformer(np.log1p), ["Amount"]),
        ])
        steps.extend([("transform", transform), ("scale", StandardScaler())])
    steps.append(("classifier", estimator[family](**spec["parameters"])))
    return Pipeline(steps)


def fit(name, frame):
    model = build(name).fit(frame[FEATURES], frame["Class"])
    if isinstance(model[-1], RandomForestClassifier):
        # Keep the summation order fixed at inference, including for tied scores.
        model.set_params(classifier__n_jobs=1)
    return model


def scores(model, frame):
    values = model.predict_proba(frame[FEATURES])[:, 1]
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid model scores.")
    return values
