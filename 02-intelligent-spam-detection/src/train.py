"""Stratified selection on training data only."""

from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import FOLDS, SEED, TEST_SIZE
from .data_loader import normalize
from .preprocessing import REPRESENTATIONS, features


def split(frame):
    if frame.message.map(normalize).duplicated().any():
        raise ValueError("Deduplicate messages before splitting.")
    return train_test_split(
        frame, test_size=TEST_SIZE, random_state=SEED, stratify=frame.label
    )


def candidates():
    models = {"Dummy": DummyClassifier(strategy="most_frequent")}
    for alpha in (0.1, 1.0):
        models[f"Multinomial NB / {alpha}"] = MultinomialNB(alpha=alpha)
        models[f"Complement NB / {alpha}"] = ComplementNB(alpha=alpha)
    for weight in (None, "balanced"):
        for c in (1, 4):
            suffix = f" / C={c} / {weight or 'uniform'}"
            models["Logistic regression" + suffix] = LogisticRegression(
                C=c, class_weight=weight, solver="liblinear", random_state=SEED
            )
            models["Linear SVM" + suffix] = LinearSVC(
                C=c, class_weight=weight, dual=True, max_iter=5000, random_state=SEED
            )
    return models


def classification_metrics(y, predicted):
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "macro_f1": f1_score(y, predicted, average="macro", zero_division=0),
    }


def folds(train):
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    return cv.split(train.message, train.label)


def compare(train):
    """Fit each feature pipeline once per fold and reuse its sparse matrices."""
    rows = []
    y = train.label.eq("spam").astype(int).to_numpy()
    for fold, (fit, valid) in enumerate(folds(train), 1):
        for kind in REPRESENTATIONS:
            transform = features(kind)
            x_fit = transform.fit_transform(train.message.iloc[fit])
            x_valid = transform.transform(train.message.iloc[valid])
            for name, model in candidates().items():
                if name == "Dummy" and kind != "words":
                    continue
                model.fit(x_fit, y[fit])
                metrics = classification_metrics(y[valid], model.predict(x_valid))
                rows.append(dict(model=name, features=kind, fold=fold, **metrics))

    scores = pd.DataFrame(rows)
    grouped = scores.groupby(["model", "features"])
    means = grouped[["accuracy", "precision", "recall", "f1", "macro_f1"]].mean()
    means["f1_sd"] = grouped.f1.std()
    ranking = means.reset_index().sort_values(
        ["f1", "precision", "model", "features"],
        ascending=[False, False, True, True],
        ignore_index=True,
    )
    return ranking, scores


def fit_winner(train, winner):
    model = clone(candidates()[winner["model"]])
    pipeline = Pipeline(
        [("features", features(winner["features"])), ("classifier", model)]
    )
    start = perf_counter()
    pipeline.fit(train.message, train.label.eq("spam").astype(int))
    return pipeline, perf_counter() - start
