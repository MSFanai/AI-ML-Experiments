"""Grouped model selection, independent calibration and routing validation."""

import pickle
from collections import defaultdict
from time import perf_counter

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .artifacts import load, save
from .config import RESULTS, SEED, TASKS, write_json
from .data import folds, load_data, mapping, partitions
from .preprocessing import vectorizer
from .routing import decisions, select_threshold


def candidates():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Multinomial NB": MultinomialNB(alpha=0.1),
        "Complement NB": ComplementNB(alpha=0.1),
        "Logistic": LogisticRegression(
            C=4, solver="saga", tol=0.001, max_iter=300, random_state=SEED
        ),
        "Linear SVM C=1": LinearSVC(C=1, dual=True, random_state=SEED),
        "Linear SVM C=4": LinearSVC(C=4, dual=True, random_state=SEED),
    }


def macro(y, predicted):
    return float(f1_score(y, predicted, average="macro", zero_division=0))


def compare(train):
    """Share the training-only TF-IDF stage across classifiers in a fold."""
    trials = defaultdict(list)
    for fold, (left, right) in enumerate(folds(train, 3), 1):
        fit, val = train.iloc[left], train.iloc[right]
        for features in ("word", "char"):
            start = perf_counter()
            encoder = make_pipeline(vectorizer(features))
            x = encoder.fit_transform(fit.instruction)
            fit_time = perf_counter() - start
            start = perf_counter()
            z = encoder.transform(val.instruction)
            transform_time = perf_counter() - start
            for task in TASKS:
                for name, model in candidates().items():
                    if name == "Dummy" and features == "char":
                        continue
                    start = perf_counter()
                    model.fit(x, fit[task])
                    seconds = fit_time + perf_counter() - start
                    start = perf_counter()
                    prediction = model.predict(z)
                    inference = transform_time + perf_counter() - start
                    size = len(pickle.dumps((encoder, model), protocol=5))
                    trials[task, features, name].append((
                        macro(val[task], prediction), macro(fit[task], model.predict(x)),
                        seconds, 1000 * inference / len(val), size,
                    ))
            print(f"Completed fold {fold}/3 for {features}", flush=True)
    results = []
    for (task, features, model), rows in trials.items():
        scores, training, seconds, ms, size = np.array(rows).T
        results.append({
            "task": task, "features": features, "model": model,
            "folds": scores.tolist(), "mean": float(scores.mean()), "std": float(scores.std()),
            "train_mean": float(training.mean()), "fit_seconds": float(seconds.mean()),
            "ms_per_message": float(ms.mean()), "bytes": int(size.mean()),
        })
    return results


def choose(rows, task):
    # Exact score ties favor stability, inference latency and smaller pipelines.
    return min((r for r in rows if r["task"] == task),
               key=lambda r: (-r["mean"], r["std"], r["ms_per_message"], r["bytes"]))


def fit_model(row, train, calibration):
    task = row["task"]
    pipeline = make_pipeline(vectorizer(row["features"]), candidates()[row["model"]])
    pipeline.fit(train.instruction, train[task])
    # The frozen pipeline never refits on calibration messages. Adapt sklearn's
    # prediction folds to the least represented class in small experiments.
    support = calibration[task].value_counts().reindex(pipeline.classes_, fill_value=0)
    if support.min() < 2 or set(calibration[task]) != set(pipeline.classes_):
        raise ValueError("Calibration needs at least two examples of each training class")
    model = CalibratedClassifierCV(
        FrozenEstimator(pipeline), method="sigmoid", ensemble=False, cv=min(5, int(support.min()))
    )
    model.fit(calibration.instruction, calibration[task])
    return model


def train_models():
    start = perf_counter()
    _, frame, _ = load_data()
    parts = partitions(frame)
    train, review = parts["train"], parts["review"]
    labels = mapping(train)
    scores = compare(train)
    selected = {task: choose(scores, task) for task in TASKS}
    models, times, settings = {}, {}, {}
    for task, row in selected.items():
        print("Selected", row, flush=True)
        before = perf_counter()
        model = fit_model(row, train, parts["calibration"])
        times[task] = perf_counter() - before
        models[task] = model
        vector, classifier = model.estimator.estimator.steps
        settings[task] = {
            "vectorizer": {k: v for k, v in vector[1].get_params().items()
                           if k not in ("dtype", "preprocessor")},
            "preprocessor": "src.preprocessing.normalize",
            "classifier": classifier[1].get_params(),
            "classes": model.classes_.tolist(),
            "calibration": "sigmoid",
        }
    output = decisions(models, review.instruction, labels)
    policy = select_threshold(output, review)
    metadata = {
        "selected": selected, "intent_to_category": labels, "seed": SEED,
        "settings": settings, "review_validation": policy,
        "refit_and_calibrate_seconds": times,
        "training_seconds": perf_counter() - start,
    }
    info = save(models, metadata)
    restored, _ = load()
    for task in TASKS:
        np.testing.assert_allclose(
            restored[task].predict_proba(review.instruction),
            models[task].predict_proba(review.instruction), rtol=0, atol=0,
        )
    write_json(RESULTS / "validation.json", {**info, "cv": scores})
    print("Persistence verified.", policy, info["bytes"], "bytes")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train_models()
