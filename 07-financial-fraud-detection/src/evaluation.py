"""Evaluation with fraud as the positive class. Undefined ratios are null."""
import math
from statistics import NormalDist

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import BANDS, BUDGET, SCALE


def ratio(num, den):
    return float(num / den) if den else None


def wilson(k, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(0.975)
    center = k + z**2 / 2
    delta = z * math.sqrt(k * (1 - k / n) + z**2 / 4)
    return [max(0., (center - delta) / (n + z**2)),
            min(1., (center + delta) / (n + z**2))]


def counts(y, alert):
    tn, fp, fn, tp = np.bincount(2 * y.astype(int) + alert, minlength=4).tolist()
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, fraud=tp + fn, legitimate=tn + fp)


def class_metrics(hit, wrong, missed):
    return dict(precision=ratio(hit, hit + wrong), recall=ratio(hit, hit + missed),
                f1=ratio(2 * hit, 2 * hit + wrong + missed))


def evaluate(y, score, alert, amount):
    y, score, alert, amount = map(np.asarray, (y, score, alert, amount))
    y, alert = y.astype(bool), alert.astype(bool)
    c = counts(y, alert)
    tp, fp, tn, fn = (c[k] for k in ("tp", "fp", "tn", "fn"))
    pos, neg = tp + fn, tn + fp
    fraud = class_metrics(tp, fp, fn)
    legit = class_metrics(tn, fn, fp)
    both = pos > 0 and neg > 0
    total = math.fsum(amount[y])
    flagged = math.fsum(amount[y & alert])
    missed = math.fsum(amount[y & ~alert])
    maximum = neg * BUDGET // SCALE
    return dict(
        **c, rows=len(y), alerts=tp + fp, alert_fraction=ratio(tp + fp, len(y)),
        by_class={"0": legit, "1": fraud}, missed_fraud_rate=ratio(fn, pos),
        zero_recall=fraud["recall"] == 0,
        macro_f1=(fraud["f1"] + legit["f1"]) / 2 if None not in (fraud["f1"], legit["f1"]) else None,
        accuracy=ratio(tp + tn, len(y)),
        balanced_accuracy=(tp / pos + tn / neg) / 2 if both else None,
        ap=float(average_precision_score(y, score)) if pos else None,
        roc_auc=float(roc_auc_score(y, score)) if both else None,
        recall_ci95=wilson(tp, pos), fpr_ci95=wilson(fp, neg),
        fpr=ratio(fp, neg), fp_per_10000=ratio(fp * SCALE, neg),
        budget_met=fp <= maximum if neg else None, max_fp=maximum,
        excess_fp=max(0, fp - maximum),
        excess_per_10000=ratio(max(0, fp * SCALE - BUDGET * neg), neg),
        amounts=dict(total=total, flagged=flagged, missed=missed, fraction=ratio(flagged, total)))


def amount_bands(y, alert, amount):
    y, alert, amount = map(np.asarray, (y, alert, amount))
    bands = []
    for low, high in zip(BANDS, [*BANDS[1:], np.inf]):
        mask = (amount >= low) & (amount < high)
        c = counts(y[mask], alert[mask])
        bands.append(dict(band=f"[{low}, {high})" if np.isfinite(high) else f"{low}+",
                          **c, rows=int(mask.sum()), sparse=min(c["fraud"], c["legitimate"]) < 10))
    for key, value in counts(y, alert).items():
        if sum(b[key] for b in bands) != value:
            raise ValueError("Amount bands do not reconcile.")
    return bands
