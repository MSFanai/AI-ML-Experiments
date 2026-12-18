"""Run the full reproducible workflow from the experiment folder."""

import json

import pandas as pd

from .artifact import save, versions
from .config import FOLDS, RESULTS, SEED, TEST_SIZE
from .data_loader import SHA256, URL, acquire, validate
from .eda import explore
from .evaluate import calibrate, evaluate
from .explain import word_weights
from .plots import model_plots, training_plots
from .train import compare, fit_winner, split


def prepare():
    frame, audit = validate(acquire())
    train, test = split(frame)
    audit.update(
        train_counts=train.label.value_counts().to_dict(),
        test_counts=test.label.value_counts().to_dict(),
    )
    return train, test, audit


def analyze(train, audit):
    RESULTS.mkdir(exist_ok=True)
    lengths, words, patterns = explore(train)
    lengths.to_csv(RESULTS / "lengths.csv")
    patterns.to_csv(RESULTS / "patterns.csv")
    training_plots(audit, train, words, patterns)
    return lengths, patterns


def finish(train, test, audit, ranking, scores):
    winner = ranking.iloc[0].to_dict()
    pipeline, elapsed = fit_winner(train, winner)
    calibrator = calibrate(pipeline, train)
    report, errors, score = evaluate(pipeline, calibrator, test)
    weights = word_weights(pipeline, train)
    metadata = {
        "dataset": dict(url=URL, sha256=SHA256, **audit),
        "config": {
            "seed": SEED,
            "test_size": TEST_SIZE,
            "folds": FOLDS,
            "selection": "mean spam F1, then precision",
            "calibration": "out-of-fold sigmoid" if calibrator else None,
            "classifier": pipeline["classifier"].get_params(),
            "vectorizers": {
                name: {
                    k: vec.get_params()[k]
                    for k in (
                        "analyzer",
                        "ngram_range",
                        "token_pattern",
                        "min_df",
                        "sublinear_tf",
                    )
                }
                for name, vec in pipeline["features"]["tfidf"].transformer_list
            },
        },
        "model_type": type(pipeline["classifier"]).__name__,
        "winner": winner,
        "refit_seconds": elapsed,
        "features": len(pipeline["features"].get_feature_names_out()),
        "holdout": report,
        "versions": versions(),
    }
    RESULTS.mkdir(exist_ok=True)
    ranking.to_csv(RESULTS / "model_comparison.csv", index=False)
    scores.to_csv(RESULTS / "fold_metrics.csv", index=False)
    errors.to_csv(RESULTS / "errors.csv")
    pd.concat([weights.head(10), weights.tail(10)]).to_csv(
        RESULTS / "word_weights.csv", index=False
    )
    model_plots(ranking, report, test.label.eq("spam").astype(int), score, weights)
    (RESULTS / "metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    save(pipeline, calibrator, metadata)
    return metadata, errors


def main():
    train, test, audit = prepare()
    print("Data validated", audit, flush=True)
    analyze(train, audit)
    ranking, scores = compare(train)
    print("Selected configuration", ranking.iloc[0].to_dict(), flush=True)
    metadata, errors = finish(train, test, audit, ranking, scores)
    print(json.dumps(metadata["holdout"], indent=2))
    print(errors.to_string())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Experiment failed: {exc}") from exc
