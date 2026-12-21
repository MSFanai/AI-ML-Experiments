"""Evaluate locked models on all held-out tickets, including review cases."""

from collections import Counter
from time import perf_counter

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    log_loss,
)
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .artifacts import load
from .config import RESULTS, TASKS, read_json, write_json
from .data import load_data, partitions
from .preprocessing import vectorizer
from .routing import decisions, policy_metrics


def metrics(truth, predicted):
    labels = sorted(set(truth) | set(predicted))
    report = classification_report(truth, predicted, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {name: report[name] for name in labels},
        "confusion": confusion_matrix(truth, predicted, labels=labels).tolist(),
    }


def overlap(train, test):
    """Nearest train cosine in character TF-IDF space, with bounded memory."""
    encoder = make_pipeline(vectorizer("char"))
    reference = encoder.fit_transform(train.instruction).T
    query = encoder.transform(test.instruction)
    chunks = [
        (query[i:i + 128] @ reference).max(axis=1).toarray().ravel()
        for i in range(0, len(test), 128)
    ]
    return np.concatenate(chunks)


def evaluate(persist=True):
    models, info = load()
    if read_json(RESULTS / "validation.json")["sha256"] != info["sha256"]:
        raise ValueError("Validation record does not match the fitted models")
    _, frame, _ = load_data()
    parts = partitions(frame)
    train, test = parts["train"], parts["test"]
    start = perf_counter()
    output = decisions(models, test.instruction, info["intent_to_category"])
    elapsed = perf_counter() - start
    threshold = info["review_validation"]["threshold"]
    similarity = overlap(train, test)
    close = similarity >= 0.90
    result = {
        "sha256": info["sha256"], "rows": len(test),
        "inference_seconds": elapsed, "ms_per_message": 1000 * elapsed / len(test),
        "routing": policy_metrics(output, test, threshold),
        "similarity": {"median": float(np.median(similarity)),
                       "cosine_ge_0.90": int(close.sum()), "cosine_lt_0.90": int((~close).sum())},
    }
    for task in TASKS:
        baseline = DummyClassifier(strategy="most_frequent").fit(train.instruction, train[task])
        probabilities = models[task].predict_proba(test.instruction)
        predicted = output[task]
        wrong = predicted != test[task].to_numpy()
        pairs = Counter(zip(test[task][wrong], predicted[wrong]))
        result[task] = {
            **metrics(test[task], predicted),
            "log_loss": log_loss(test[task], probabilities, labels=models[task].classes_),
            "baseline": metrics(test[task], baseline.predict(test.instruction)),
            "errors": int(wrong.sum()), "errors_ge_0.90_similarity": int((wrong & close).sum()),
            "confusions": [{"actual": a, "predicted": b, "count": n}
                           for (a, b), n in pairs.most_common()],
        }
        print(task, {k: v for k, v in result[task].items() if isinstance(v, (int, float))})
        print(result[task]["confusions"])
    if persist:
        write_json(RESULTS / "test.json", result)
    print(result["routing"], result["similarity"], elapsed)
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
