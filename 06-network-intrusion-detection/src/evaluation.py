"""Binary metrics. A None value denotes an undefined quantity."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from .config import FPR_LIMIT, SPARSE
from .schema import LABELS


def ratio(a, b):
    return a / b if b else None


def counts(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def class_metrics(correct, false, missed):
    return {
        "precision": ratio(correct, correct + false),
        "recall": ratio(correct, correct + missed),
        "f1": ratio(2 * correct, 2 * correct + false + missed),
    }


def metrics(y, pred, scores=None):
    matrix = counts(y, pred)
    tn, fp, fn, tp = matrix.values()
    benign = class_metrics(tn, fn, fp)
    intrusion = class_metrics(tp, fp, fn)
    both = bool((tn + fp) and (tp + fn))
    result = {
        **matrix, "benign": benign, "intrusion": intrusion,
        "accuracy": ratio(tp + tn, len(y)),
        "balanced_accuracy": (benign["recall"] + intrusion["recall"]) / 2 if both else None,
        "macro_f1": (benign["f1"] + intrusion["f1"]) / 2 if both else None,
        "fpr": ratio(fp, fp + tn), "miss_rate": ratio(fn, fn + tp),
        "per_1000": ratio(1000 * fp, fp + tn),
    }
    if scores is not None:
        result["roc_auc"] = float(roc_auc_score(y, scores)) if both else None
        result["average_precision"] = float(average_precision_score(y, scores)) if both else None
    return result


def choose_threshold(y, scores, limit=FPR_LIMIT):
    """Inclusive cutoffs, evaluating tied scores together in descending order."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (scores.shape != y.shape or not np.array_equal(np.unique(y), [0, 1])
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Need both classes and matching finite scores in [0, 1]")
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])
    cutoffs = np.r_[np.nextafter(1.0, 2.0), sorted_scores[ends]]
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    eligible = np.flatnonzero(fp / fp[-1] <= limit)
    best = eligible[np.lexsort((-cutoffs[eligible], fp[eligible], -tp[eligible]))[0]]
    threshold = float(cutoffs[best])
    return {"threshold": threshold, "never_alert": bool(best == 0),
            "cutoffs": len(cutoffs), "limit": limit,
            "oof": metrics(y, scores >= threshold, scores)}


def category_errors(categories, pred):
    result = {}
    for label, code in LABELS.items():
        mask = categories.to_numpy() == label
        n = int(mask.sum())
        errors = int((pred[mask] != code).sum())
        result[label] = {"class": code, "rows": n, "sparse": n < SPARSE,
                         "errors": errors, "rate": ratio(errors, n)}
    return result
