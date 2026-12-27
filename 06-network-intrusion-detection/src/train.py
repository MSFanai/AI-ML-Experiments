"""Run selection on training folds and evaluate the frozen rule once."""
import json

from threadpoolctl import threadpool_limits

from .artifact import save, versions
from .config import BUNDLE, FOLDS, OUTER, REPORT, ROOT, SEED, SPARSE, THREADS
from .data import audit, load
from .evaluation import category_errors, choose_threshold, metrics
from .figures import render
from .pipelines import GRID, build
from .schema import FEATURES, SHORTCUTS, TARGET, encode
from .selection import cross_validate, explore, importance, winner
from .splits import split


def benchmark(frame, source, root, grid=GRID):
    categories = frame[TARGET]
    x = frame[FEATURES]
    train, test, folds, partitions = split(x, categories)
    xt = x.iloc[train]
    yt = encode(categories.iloc[train])
    report = {
        "source": source, "audit": audit(frame), "versions": versions(),
        "configuration": {"seed": SEED, "threads": THREADS, "outer": OUTER, "inner": FOLDS,
                          "sparse_below": SPARSE, "removed_for_groups": SHORTCUTS},
        "split": partitions, "exploration": explore(xt, yt),
    }
    print("Split sizes:", len(train), len(test), flush=True)
    summaries, predictions = [], []
    for candidate in grid:
        summary, scores = cross_validate(candidate, xt, yt, folds)
        summaries.append(summary)
        predictions.append(scores)
        print(candidate, summary["macro_f1"], flush=True)

    index = winner(summaries)
    chosen = grid[index]
    oof = predictions[index]
    rule = choose_threshold(yt, oof)
    report.update(candidates=summaries, selected=index, rule=rule)
    report["reduced"], _ = cross_validate(chosen, xt, yt, folds, reduced=True)
    report["importance"] = importance(chosen, xt, yt, folds[0])
    model = build(chosen).fit(xt, yt)
    baseline = build(("Prior", {})).fit(xt, yt)
    settings = model.named_steps["model"].get_params()
    report["selected_parameters"] = settings
    metadata = {"source": source, "split": partitions["train"]["indices_sha256"],
                "family": chosen[0], "parameters": settings, "seed": SEED}
    save(model, rule["threshold"], metadata, root / BUNDLE)

    # Holdout scores are computed once and shared by both rules and all plots.
    actual = categories.iloc[test]
    y = encode(actual)
    scores = model.predict_proba(x.iloc[test])[:, 1]
    prior = baseline.predict_proba(x.iloc[test])[:, 1]
    alerts = scores >= rule["threshold"]
    report["holdout"] = {
        "frozen": metrics(y, alerts, scores), "default_0.5": metrics(y, scores >= 0.5, scores),
        "prior": metrics(y, prior > 0.5, prior),
    }
    report["category_errors"] = category_errors(actual, alerts)
    report["target_met"] = report["holdout"]["frozen"]["fpr"] <= rule["limit"]
    output = root / REPORT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    render(report, output.parent / "figures", yt, oof, y, scores)
    return report


def run(frame, source, root=ROOT, grid=GRID):
    with threadpool_limits(limits=THREADS):
        return benchmark(frame, source, root, grid)


if __name__ == "__main__":
    results = run(*load())
    print(json.dumps({"rule": results["rule"], "holdout": results["holdout"],
                      "target_met": results["target_met"]}, indent=2))
