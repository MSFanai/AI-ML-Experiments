"""Binary metrics, training-only threshold selection and timed evaluation."""

from numbers import Real
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import metrics as sk

from .config import SEED


def validate_threshold(threshold: float) -> None:
    """Require a real probability, including either endpoint."""
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise ValueError("Threshold must be a number")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")


def classify(probabilities, threshold: float) -> np.ndarray:
    """Include observations exactly at the decision boundary."""
    validate_threshold(threshold)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected a vector of probabilities in [0, 1]")
    return (p >= threshold).astype(int)


def metrics(y, probabilities, threshold: float = 0.5) -> dict:
    """Compute ranking and decision metrics. Positive means churn."""
    y, probabilities = _binary_scores(y, probabilities)
    pred = classify(probabilities, threshold)
    tn, fp, fn, tp = sk.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, _ = sk.precision_recall_curve(y, probabilities)
    return {
        "accuracy": sk.accuracy_score(y, pred),
        "balanced_accuracy": sk.balanced_accuracy_score(y, pred),
        "precision": sk.precision_score(y, pred, zero_division=0),
        "recall": sk.recall_score(y, pred, zero_division=0),
        "f1": sk.f1_score(y, pred, zero_division=0),
        "roc_auc": sk.roc_auc_score(y, probabilities),
        "average_precision": sk.average_precision_score(y, probabilities),
        "pr_auc": float(sk.auc(recall, precision)),
        "specificity": float(tn / (tn + fp)),
        "mcc": sk.matthews_corrcoef(y, pred),
        "brier": sk.brier_score_loss(y, probabilities),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fit_score(model, x_train, y_train, x_eval, y_eval) -> tuple:
    """Measure fit and batch prediction time separately from metric calculation."""
    for features, target in ((x_train, y_train), (x_eval, y_eval)):
        if not features.index.is_unique or not features.index.equals(target.index):
            raise ValueError("Feature and label indices must be unique and aligned")
    if not x_train.index.intersection(x_eval.index).empty:
        raise ValueError("Training and evaluation rows overlap")
    start = perf_counter()
    model.fit(x_train, y_train)
    fitted = perf_counter()
    p = model.predict_proba(x_eval)[:, 1]
    scored = perf_counter()
    return p, {**metrics(y_eval, p), "train_seconds": fitted - start,
               "inference_seconds": scored - fitted}


def _binary_scores(y, scores) -> tuple[np.ndarray, np.ndarray]:
    """Check binary labels and positional pairing for all scoring operations."""
    labels = np.asarray(y)
    p = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != p.shape or set(labels) != {0, 1}:
        raise ValueError("Expected matching vectors with both classes 0 and 1")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Scores must be probabilities in [0, 1]")
    return labels, p


def optimize_threshold(y, oof) -> tuple[float, pd.DataFrame]:
    """Count scores at or above each cutoff, taking the first maximum F1."""
    labels, scores = _binary_scores(y, oof)
    thresholds = np.arange(1, 100) / 100
    positives = np.sort(scores[labels == 1])
    # Left insertion keeps scores exactly equal to the threshold in the call list.
    tp = len(positives) - np.searchsorted(positives, thresholds, side="left")
    calls = len(scores) - np.searchsorted(np.sort(scores), thresholds, side="left")
    curve = pd.DataFrame({
        "threshold": thresholds,
        "precision": tp / np.maximum(calls, 1),
        "recall": tp / len(positives),
        "f1": 2 * tp / (calls + len(positives)),
        "contacts": calls,
        "true_positives": tp,
        "false_positives": calls - tp,
        "false_negatives": len(positives) - tp,
    })
    return float(thresholds[curve.f1.argmax()]), curve


def bootstrap_intervals(y, p, threshold: float, repeats: int = 1000) -> dict:
    """Estimate 95% percentile intervals for a frozen policy at fixed class counts."""
    if repeats < 1:
        raise ValueError("At least one bootstrap sample is required")
    labels, scores = _binary_scores(y, p)
    decisions = classify(scores, threshold)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(repeats):
        pos = rng.choice(positive, size=len(positive))
        neg = rng.choice(negative, size=len(negative))
        sample = np.concatenate([pos, neg])
        tp = decisions[pos].sum()
        calls = tp + decisions[neg].sum()
        rows.append({
            "roc_auc": sk.roc_auc_score(labels[sample], scores[sample]),
            "precision": tp / max(calls, 1),
            "recall": tp / len(pos),
            "f1": 2 * tp / (calls + len(pos)),
        })
    limits = pd.DataFrame(rows).quantile([0.025, 0.975])
    return {
        "method": "stratified percentile bootstrap",
        "repeats": repeats,
        "seed": SEED,
        "limits_95": limits.to_dict(orient="list"),
    }
