"""Small deterministic candidate search with explicit out-of-fold predictions."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import FOLDS, SEED
from .evaluate import fit_score, optimize_threshold
from .preprocessing import build_pipeline


def folds(n: int = FOLDS) -> StratifiedKFold:
    """Generate the same shuffled stratified partitions for every candidate."""
    return StratifiedKFold(n, shuffle=True, random_state=SEED)


def calibrated(estimator: BaseEstimator) -> CalibratedClassifierCV:
    """Learn a sigmoid on inner validation scores, refit the pipeline on all rows."""
    return CalibratedClassifierCV(estimator, cv=folds(3), method="sigmoid",
                                  ensemble=False, n_jobs=1)


def candidates() -> dict[tuple[str, str], BaseEstimator]:
    """Declare the search space before observing validation or test scores."""
    models = {}

    def add(name, key, estimator, oversample=False, svm=False):
        pipeline = build_pipeline(estimator, oversample)
        models[name, key] = calibrated(pipeline) if svm else pipeline

    add("Dummy", "prior", DummyClassifier(strategy="prior"))
    for c in [0.01, 0.1, 1, 10]:
        lr = LogisticRegression(C=c, max_iter=1500, random_state=SEED)
        add("Logistic regression", f"C={c}", lr)
        if c == 1:
            weighted = clone(lr).set_params(class_weight="balanced")
            add("Logistic regression", "balanced C=1", weighted)
            add("Logistic regression", "oversample C=1", clone(lr), oversample=True)
    for k in [5, 25, 75]:
        add("KNN", f"k={k}", KNeighborsClassifier(n_neighbors=k, n_jobs=1))
    for depth in [3, 5, 9]:
        add("Decision tree", f"depth={depth}", DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=20, random_state=SEED))
    for leaf, weight in [(1, None), (10, None), (10, "balanced"), (30, None)]:
        add("Random forest", f"leaf={leaf} weight={weight}", RandomForestClassifier(
            n_estimators=150, min_samples_leaf=leaf, class_weight=weight,
            random_state=SEED, n_jobs=1))
    for c in [0.01, 0.1, 1]:
        add("Linear SVM", f"C={c}", LinearSVC(
            C=c, random_state=SEED, max_iter=5000), svm=True)
    for depth, trees in [(2, 100), (3, 100), (5, 150)]:
        add("XGBoost", f"depth={depth} trees={trees}", XGBClassifier(
            max_depth=depth, n_estimators=trees, learning_rate=0.06, tree_method="hist",
            random_state=SEED, n_jobs=1))
    for leaves, trees in [(5, 100), (12, 100), (24, 150)]:
        add("LightGBM", f"leaves={leaves} trees={trees}", LGBMClassifier(
            num_leaves=leaves, n_estimators=trees, learning_rate=0.06, verbosity=-1,
            random_state=SEED, n_jobs=1, deterministic=True, force_col_wise=True))
    return models


def cross_validate(
    estimator: BaseEstimator, x: pd.DataFrame, y: pd.Series
) -> tuple[np.ndarray, list[dict]]:
    """Predict every row once using an independently fitted fold pipeline."""
    if set(y) != {0, 1} or y.value_counts().min() < FOLDS:
        raise ValueError("Each class needs at least one customer per fold")
    oof = np.full(len(y), np.nan)
    scores = []
    for fold, (train, valid) in enumerate(folds().split(x, y), 1):
        p, row = fit_score(clone(estimator), x.iloc[train], y.iloc[train],
                           x.iloc[valid], y.iloc[valid])
        oof[valid] = p
        scores.append({"fold": fold, **row})
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold predictions")
    return oof, scores


@dataclass(frozen=True)
class Selection:
    """Decisions frozen before holdout evaluation."""

    finalists: dict[str, BaseEstimator]
    winner: str
    threshold: float
    calibration: dict
    curve: pd.DataFrame
    summary: pd.DataFrame
    details: pd.DataFrame


def rank_candidates(details: pd.DataFrame) -> pd.DataFrame:
    """Use stable identifiers to break exact ties independently of machine load."""
    summary = details.drop(columns="fold").groupby(["model", "candidate"]).agg(
        ["mean", "std"]
    )
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index().sort_values(
        ["roc_auc_mean", "average_precision_mean", "recall_mean", "f1_mean",
         "model", "candidate"],
        ascending=[False, False, False, False, True, True],
    )
    summary["finalist"] = ~summary.model.duplicated()
    return summary


def select(x: pd.DataFrame, y: pd.Series, models: dict | None = None) -> Selection:
    """Select a candidate, calibration and cutoff using training partitions only."""
    models = candidates() if models is None else models
    predictions, rows = {}, []
    for (name, key), estimator in models.items():
        logging.info("Cross-validating %s | %s", name, key)
        predictions[name, key], scores = cross_validate(estimator, x, y)
        rows.extend({"model": name, "candidate": key, **row} for row in scores)

    details = pd.DataFrame(rows)
    summary = rank_candidates(details)
    finalists = {
        row.model: clone(models[row.model, row.candidate])
        for row in summary[summary.finalist].itertuples()
    }
    winner, key = summary.iloc[0][["model", "candidate"]]
    oof = predictions[winner, key]
    logging.info("Selected %s | %s. Checking calibration", winner, key)
    raw = brier_score_loss(y, oof)
    already_calibrated = isinstance(finalists[winner], CalibratedClassifierCV)
    adjusted = raw
    use_sigmoid = False
    if not already_calibrated:
        alternative = calibrated(clone(finalists[winner]))
        calibrated_oof, _ = cross_validate(alternative, x, y)
        adjusted = brier_score_loss(y, calibrated_oof)
        use_sigmoid = bool(adjusted < raw - 0.0001)
        if use_sigmoid:
            finalists[winner], oof = alternative, calibrated_oof
    calibration = {
        "original_oof_brier": raw,
        "sigmoid_oof_brier": adjusted,
        "already_calibrated": already_calibrated,
        "use_sigmoid": use_sigmoid,
    }
    threshold, curve = optimize_threshold(y, oof)
    return Selection(finalists, winner, threshold, calibration, curve, summary, details)
