"""Select a pipeline on training folds and evaluate the fixed winner once."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .artifact import load_trusted, save, versions
from .data import FEATURES, LABELS, SEED, dataset, folds, holdout
from .fetch import ROOT, source_bytes
from .modeling import (
    RULE, THRESHOLD, candidates, compare, importance, probabilities, scores, select,
)
from .plots import render


def counts(labels: pd.Series) -> dict:
    return {name: int((labels == i).sum()) for i, name in enumerate(LABELS)}


def experiment(X: pd.DataFrame, y: pd.Series, audit: dict, models: dict[str, Pipeline],
               root: Path) -> dict:
    train, test = holdout(X, y)
    X_train, y_train = X.iloc[train], y.iloc[train]
    splits = folds(X_train, y_train)
    print(f"Training rows {len(train)}, reserved rows {len(test)}. {RULE}", flush=True)
    print(f"Classify as unstable at probability >= {THRESHOLD}.", flush=True)
    with threadpool_limits(limits=1):
        comparison = compare(models, X_train, y_train, splits)
        winner = select(comparison)
        print(f"Selected {winner} by training CV.", flush=True)
        model = models[winner]
        drops = importance(model, X_train, y_train, splits[0])
        start = perf_counter()
        model.fit(X_train, y_train)
        refit = perf_counter() - start

        path = root / "models" / "grid.joblib"
        save(model, path)
        restored = load_trusted(path)["pipeline"]
        np.testing.assert_array_equal(
            probabilities(model, X_train), probabilities(restored, X_train)
        )

        y_test = y.iloc[test]
        probability = probabilities(restored, X.iloc[test])
        metrics = scores(y_test, probability)

    report = {
        "dataset": audit, "versions": versions(), "seed": SEED,
        "features": FEATURES, "class_order": LABELS, "positive": "unstable",
        "threshold": THRESHOLD, "selection_rule": RULE,
        "train_counts": counts(y_train), "test_counts": counts(y_test),
        "grouped": bool(X.duplicated().any()),
        "fold_sizes": [len(valid) for _, valid in splits],
        "candidates": comparison, "selected": winner,
        "importance": drops, "importance_fold": 1, "importance_repeats": 10,
        "refit_seconds": refit, "reload_parity": True, "test": metrics,
    }
    results = root / "results"
    render(results / "figures", X_train, y_train, y_test, probability, report)
    (results / "metrics.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Original local CSV. Defaults to cache or UCI.")
    args = parser.parse_args()
    try:
        X, y, audit = dataset(source_bytes(args.csv))
        report = experiment(X, y, audit, candidates(), ROOT)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
