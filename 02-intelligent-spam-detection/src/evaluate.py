"""Measure the chosen classifier without fitting anything to holdout data."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict

from .train import classification_metrics, folds


def calibrate(pipeline, train):
    """Map out-of-fold margins to estimated probabilities without class weights."""
    if not hasattr(pipeline, "decision_function"):
        return None
    target = train.label.eq("spam").astype(int)
    margins = cross_val_predict(
        pipeline, train.message, target, cv=folds(train), method="decision_function"
    )
    return LogisticRegression().fit(margins.reshape(-1, 1), target)


def probabilities(calibrator, margins):
    return calibrator.predict_proba(np.asarray(margins).reshape(-1, 1))[:, 1]


def infer(pipeline, calibrator, texts):
    if calibrator is None:
        return pipeline.predict(texts), None
    margins = pipeline.decision_function(texts)
    return (margins > 0).astype(int), probabilities(calibrator, margins)


def evaluate(pipeline, calibrator, test):
    y = test.label.eq("spam").astype(int).to_numpy()
    start = perf_counter()
    predicted, probs = infer(pipeline, calibrator, test.message)
    elapsed = perf_counter() - start
    score = probs if probs is not None else pipeline.predict_proba(test.message)[:, 1]
    report = classification_metrics(y, predicted)
    report.update(
        roc_auc=roc_auc_score(y, score),
        average_precision=average_precision_score(y, score),
        confusion=confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        by_class=classification_report(
            y,
            predicted,
            target_names=["ham", "spam"],
            output_dict=True,
            zero_division=0,
        ),
        inference_seconds=elapsed,
    )
    if probs is not None:
        report.update(
            brier=brier_score_loss(y, probs),
            probability_at_boundary=float(probabilities(calibrator, [0])[0]),
        )
    # Only aggregate descriptors for publication. Keep messages and row IDs private.
    errors = pd.DataFrame(
        {
            "actual": test.label,
            "characters": test.message.str.len(),
            "has_digit": test.message.str.contains(r"\d"),
            "exclamation": test.message.str.contains("!", regex=False),
            "long_number": test.message.str.contains(r"\d{5}"),
        }
    ).loc[y != predicted]
    summary = errors.groupby("actual").agg(
        count=("characters", "size"),
        median_length=("characters", "median"),
        with_digit=("has_digit", "sum"),
        with_exclamation=("exclamation", "sum"),
        with_long_number=("long_number", "sum"),
    )
    return report, summary, score
