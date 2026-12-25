"""Candidate pipelines and the predeclared comparison on training folds."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import FEATURES, GAMMA, SEED, TAU, Split

THRESHOLD = 0.5
RULE = "Highest mean validation F1 for unstable, then highest mean recall, then listed order."


def features(frame: pd.DataFrame, summaries: bool = False) -> pd.DataFrame:
    """Select the same eleven fields even if a wider table reaches this step."""
    X = frame[FEATURES].copy()
    if summaries:
        for name, columns in [("tau", TAU[1:]), ("g", GAMMA[1:])]:
            consumers = X[columns]
            X[f"{name}_mean"] = consumers.mean(axis=1)
            X[f"{name}_std"] = consumers.std(axis=1, ddof=0)
            X[f"{name}_min"] = consumers.min(axis=1)
            X[f"{name}_max"] = consumers.max(axis=1)
    return X


def pipeline(classifier: object, summaries: bool = False) -> Pipeline:
    transform = FunctionTransformer(features, kw_args={"summaries": summaries})
    scale = StandardScaler() if isinstance(classifier, LogisticRegression) else "passthrough"
    return Pipeline([("features", transform), ("scale", scale), ("model", classifier)])


def candidates() -> dict[str, Pipeline]:
    models = {
        "Majority baseline": pipeline(DummyClassifier(strategy="most_frequent")),
        "Logistic regression": pipeline(LogisticRegression(max_iter=1000, random_state=SEED)),
        "Random forest": pipeline(RandomForestClassifier(
            n_estimators=200, n_jobs=1, random_state=SEED
        )),
    }
    for leaves in (15, 31):
        for summaries in (False, True):
            name = f"HGB {leaves}" + (" + summaries" if summaries else "")
            models[name] = pipeline(HistGradientBoostingClassifier(
                learning_rate=0.1, max_iter=300, max_leaf_nodes=leaves,
                early_stopping=False, random_state=SEED,
            ), summaries)
    return models


def probabilities(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    column = list(model.classes_).index(1)
    return model.predict_proba(X)[:, column]


def scores(y: pd.Series, probability: np.ndarray) -> dict:
    predicted = probability >= THRESHOLD
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted)),
        "f1": float(f1_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "miss_rate": float(fn / (fn + tp)),
        "false_alarm_rate": float(fp / (tn + fp)),
        "confusion_matrix": matrix.tolist(),
    }


def _summary(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "folds": values}


def compare(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series,
            splits: list[Split]) -> dict:
    comparison = {}
    for name, template in models.items():
        results = []
        for train, valid in splits:
            model = clone(template)
            start = perf_counter()
            model.fit(X.iloc[train], y.iloc[train])
            fitted = perf_counter()
            metrics = scores(y.iloc[valid], probabilities(model, X.iloc[valid]))
            metrics.pop("confusion_matrix")
            metrics.update(fit_seconds=fitted - start, score_seconds=perf_counter() - fitted)
            results.append(metrics)
        comparison[name] = {
            "classifier": type(template["model"]).__name__,
            "parameters": template["model"].get_params(),
            "summaries": template["features"].kw_args["summaries"],
            "standardized": isinstance(template["scale"], StandardScaler),
            "validation": {k: _summary([row[k] for row in results]) for k in results[0]},
        }
    return comparison


def select(comparison: dict) -> str:
    def rank(name: str) -> tuple[float, float]:
        validation = comparison[name]["validation"]
        return validation["f1"]["mean"], validation["recall"]["mean"]

    return max(comparison, key=rank)


def _threshold_f1(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    return float(f1_score(y, probabilities(model, X) >= THRESHOLD))


def importance(template: Pipeline, X: pd.DataFrame, y: pd.Series, split: Split) -> dict:
    """Shuffle raw fields so dependent summaries are recomputed for each repeat."""
    train, valid = split
    model = clone(template).fit(X.iloc[train], y.iloc[train])
    result = permutation_importance(
        model, X.iloc[valid], y.iloc[valid], scoring=_threshold_f1,
        n_repeats=10, random_state=SEED, n_jobs=1,
    )
    return {
        name: {"mean": float(mean), "std": float(std)}
        for name, mean, std in zip(FEATURES, result.importances_mean, result.importances_std)
    }
