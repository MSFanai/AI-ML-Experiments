"""Run the fixed offline benchmark from a verified local snapshot."""
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import (BLOCKS, BOUNDARIES, BUDGET, BUDGETS, GRID, MODEL, RAW, RESULTS,
                     SCALE, SEED, SHA256, URL)
from .data import verify
from .evaluation import amount_bands, evaluate
from .figures import render
from .persistence import save_model, save_report, versions
from .pipelines import fit, scores
from .selection import compare, decide, importance, optimize
from .splits import audit, describe_window, explore, split


@threadpool_limits.wrap(limits=1)
def run(frame, provenance, results=RESULTS, model_path=MODEL, candidates=tuple(GRID)):
    dev, cutoff, test = split(frame)
    source, unseen = audit(pd.concat([dev, cutoff, test]), len(test))
    windows = dict(development=dev, cutoff=cutoff, holdout=test)
    report = dict(
        provenance=provenance, seed=SEED, versions=versions(), audit=source,
        design=dict(boundaries=BOUNDARIES, development_blocks=BLOCKS,
                    tie_policy="Include the entire boundary timestamp on the left.",
                    ranking="Highest mean AP, then lowest population SD, then grid order.",
                    candidate_order=list(candidates),
                    tuning="Highest recall within budget, then fewest FP, then highest threshold.",
                    budget=BUDGET, denominator=SCALE, comparison=">="),
        windows={k: describe_window(w) for k, w in windows.items()},
        development=explore(dev),
        undefined="Null means zero denominator or insufficient class support. "
                  "A null threshold in no_alert mode disables all alerts.",
        intervals="Descriptive 95% Wilson intervals. Dependence can reduce effective support.",
    )
    selection = report["selection"] = compare(dev, candidates)
    name = selection["selected"]
    print(f"Selected {name}. Computing validation importance.", flush=True)
    report["importance"] = importance(dev, name)
    prior = fit("Prior", dev)
    model = fit(name, dev)
    policies, curve = optimize(cutoff["Class"], scores(model, cutoff), BUDGETS)
    report["cutoff"] = policies
    rule = report["frozen_rule"] = policies[str(BUDGET)]["rule"]
    save_model(model, name, rule, model_path)

    # Score each fitted pipeline once on the untouched window.
    pred, reference = scores(model, test), scores(prior, test)
    alert = decide(pred, rule)
    y, amount = test["Class"].to_numpy(), test.Amount.to_numpy()
    report["holdout"] = dict(
        frozen=evaluate(y, pred, alert, amount),
        half=evaluate(y, pred, pred >= 0.5, amount),
        prior=evaluate(y, reference, reference >= 0.5, amount))
    report["unseen"] = dict(coverage=float(unseen.mean()),
                            **evaluate(y[unseen], pred[unseen], alert[unseen], amount[unseen]))
    report["amount_bands"] = amount_bands(y, alert, amount)
    render(report, curve, y, pred, results / "figures")
    save_report(report, results / "data.json")
    return report


def main():
    try:
        frame = verify(RAW)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Check the local source with python -m src.data. {error}") from None
    report = run(frame, dict(url=URL, sha256=SHA256, dataset="Credit Card Fraud Detection",
                             authors="Worldline and ULB Machine Learning Group"))
    print(report["frozen_rule"], report["holdout"]["frozen"])


if __name__ == "__main__":
    main()
