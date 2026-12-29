"""Development-only ranking, interpretation and discrete review policies."""
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .config import FEATURES, GRID, IMPORTANCE_ROWS, REPEATS, SCALE, SEED
from .pipelines import fit, scores, settings
from .splits import describe_window, folds


def rank(results):
    learned = [name for name in GRID if name in results and name != "Prior"]
    return min(learned, key=lambda n: (-results[n]["mean_ap"], results[n]["sd_ap"]))


def compare(dev, candidates):
    windows = list(folds(dev))
    results = {}
    for name in candidates:
        records = []
        for train, valid in windows:
            pred = scores(fit(name, train), valid)
            y = valid["Class"]
            records.append(dict(train=describe_window(train), validation=describe_window(valid),
                                ap=float(average_precision_score(y, pred)),
                                roc_auc=float(roc_auc_score(y, pred))))
        ap = [r["ap"] for r in records]
        results[name] = dict(**settings(name), folds=records,
                             mean_ap=float(np.mean(ap)), sd_ap=float(np.std(ap)))
        print(f"{name}: mean AP {np.mean(ap):.6f}", flush=True)
    winner = rank(results)
    return dict(candidates=results, selected=winner,
                prior_competitive=results["Prior"]["mean_ap"] >= results[winner]["mean_ap"])


def importance(dev, name):
    train, valid = list(folds(dev))[-1]
    model = fit(name, train)
    if len(valid) > IMPORTANCE_ROWS:
        valid, _ = train_test_split(valid, train_size=IMPORTANCE_ROWS,
                                    stratify=valid["Class"], random_state=SEED)
    result = permutation_importance(model, valid[FEATURES], valid["Class"],
                                    scoring="average_precision", random_state=SEED,
                                    n_repeats=REPEATS, n_jobs=1)
    return dict(rows=len(valid), fraud=int(valid["Class"].sum()), repeats=REPEATS,
                baseline_ap=float(average_precision_score(valid["Class"], scores(model, valid))),
                features={k: dict(mean=float(m), sd=float(s)) for k, m, s in
                          zip(FEATURES, result.importances_mean, result.importances_std)})


def optimize(y, score, budgets):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if y.ndim != 1 or y.shape != score.shape or set(y) != {0, 1}:
        raise ValueError("Expected aligned scores and both classes.")
    if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid scores.")
    order = np.argsort(-score, kind="stable")
    s = score[order]
    # Only ends of equal-score groups can be achieved with a >= rule.
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[ends]]
    fp = np.r_[0, ends + 1] - tp
    positives, negatives = int(tp[-1]), int(fp[-1])
    policies = {}
    for budget in budgets:
        if type(budget) is not int or not 0 <= budget <= SCALE:
            raise ValueError("Invalid budget.")
        # First maximum also minimizes FP and prefers the highest threshold.
        feasible = fp * SCALE <= budget * negatives
        i = int(np.argmax(np.where(feasible, tp, -1)))
        alerts = int(tp[i] + fp[i])
        policies[str(budget)] = dict(
            rule={"mode": "threshold", "threshold": float(s[ends[i - 1]])} if i else
                 {"mode": "no_alert", "threshold": None},
            tp=int(tp[i]), fp=int(fp[i]), alerts=alerts, max_fp=budget * negatives // SCALE,
            precision=float(tp[i] / alerts) if alerts else None,
            recall=float(tp[i] / positives), zero_recall=not bool(tp[i]),
            fp_per_10000=float(fp[i] * SCALE / negatives))
    return policies, (fp * SCALE / negatives, tp / positives)


def decide(score, rule):
    if rule == {"mode": "no_alert", "threshold": None}:
        return np.zeros(len(score), dtype=bool)
    t = rule.get("threshold")
    if rule.get("mode") != "threshold" or type(t) not in (int, float) or not 0 <= t <= 1:
        raise ValueError("Invalid decision rule.")
    return np.asarray(score) >= t
