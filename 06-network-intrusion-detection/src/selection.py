"""Selection and diagnostics restricted to training folds."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import REPEATS, SAMPLE, SEED
from .evaluation import metrics
from .pipelines import build
from .schema import CATEGORICAL, NUMERIC, REDUCED


def explore(x, y):
    numeric = x[NUMERIC]
    varying = numeric.loc[:, numeric.nunique() > 1]
    corr = varying.corrwith(pd.Series(y, index=x.index)).dropna()
    strongest = corr.abs().nlargest(10).index
    return {
        "missing": x.isna().sum().to_dict(),
        "constant": x.columns[x.nunique(dropna=False) <= 1].tolist(),
        "distribution": numeric.describe().T.replace({np.nan: None}).to_dict("index"),
        "pearson_with_target": corr[strongest].to_dict(),
        "categories": {
            col: pd.crosstab(x[col], y).rename(columns=str).to_dict("index")
            for col in CATEGORICAL
        },
    }


def cross_validate(candidate, x, y, folds, *, reduced=False):
    if reduced:
        x = x[REDUCED]
    scores = np.full(len(y), np.nan)
    results = []
    for train, valid in folds:
        model = build(candidate, reduced).fit(x.iloc[train], y[train])
        scores[valid] = model.predict_proba(x.iloc[valid])[:, 1]
        results.append(metrics(y[valid], model.predict(x.iloc[valid])))
    if not np.isfinite(scores).all():
        raise ValueError("Missing out-of-fold scores")
    summary = {"family": candidate[0], "settings": candidate[1], "folds": results,
               "fp_total": sum(fold["fp"] for fold in results)}
    for key in ("macro_f1", "balanced_accuracy", "fpr"):
        values = [fold[key] for fold in results]
        summary[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values))}
    return summary, scores


def winner(summaries):
    return max(range(len(summaries)), key=lambda i: (
        summaries[i]["macro_f1"]["mean"], summaries[i]["balanced_accuracy"]["mean"], -i
    ))


def importance(candidate, x, y, fold):
    train, valid = fold
    model = build(candidate).fit(x.iloc[train], y[train])
    sample = np.random.default_rng(SEED).choice(valid, min(len(valid), SAMPLE), replace=False)
    perm = permutation_importance(
        model, x.iloc[sample], y[sample], scoring="f1_macro",
        n_repeats=REPEATS, random_state=SEED, n_jobs=1,
    )
    return {"fold": 0, "rows": len(sample), "repeats": REPEATS,
            "features": {name: {"mean": float(mean), "sd": float(sd)}
                         for name, mean, sd in zip(x.columns, perm.importances_mean,
                                                   perm.importances_std)}}
