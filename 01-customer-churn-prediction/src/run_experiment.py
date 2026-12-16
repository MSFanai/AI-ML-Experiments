"""Run from the project root with python -m src.run_experiment."""

import hashlib
import logging
import platform
from importlib.metadata import version
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from .artifact import decisions, save_model
from .config import DATA, FOLDS, MODEL, RESULTS, ROOT, SEED
from .data_loader import load_data, split_data
from .eda import explore
from .evaluate import bootstrap_intervals, fit_score, metrics
from .explain import explain
from .plots import comparison_plots, decision_plots
from .train import Selection, select
from .utils import style, write_json


def evaluate_finalists(
    selection: Selection, x: pd.DataFrame, y: pd.Series,
    test: pd.DataFrame, truth: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Refit each frozen configuration and evaluate it once on the holdout."""
    scores, probabilities = [], {}
    for name, model in selection.finalists.items():
        logging.info("Refitting and evaluating %s", name)
        p, row = fit_score(model, x, y, test, truth)
        probabilities[name] = p
        scores.append({"model": name, "threshold": 0.5, **row})
    return pd.DataFrame(scores), probabilities


def selected_summary(selection: Selection, table, truth, p) -> dict:
    """Report the frozen policy with conditional holdout uncertainty."""
    winner = selection.winner
    row = table.set_index("model").loc[winner]
    best = selection.summary.iloc[0]
    chosen = metrics(truth, p, selection.threshold)
    for timing in ["train_seconds", "inference_seconds"]:
        chosen[timing] = float(row[timing])
    return {
        "model": winner,
        "candidate": best.candidate,
        "cv_roc_auc": float(best.roc_auc_mean),
        "cv_roc_auc_std": float(best.roc_auc_std),
        "threshold": selection.threshold,
        "oof_f1": float(selection.curve.f1.max()),
        "calibration": selection.calibration,
        "test": chosen,
        "uncertainty": bootstrap_intervals(truth, p, selection.threshold),
    }


def profile_sensitivity(train, test, truth, scores, threshold: float) -> dict:
    """Measure performance on customers with previously unseen feature profiles."""
    matches = pd.MultiIndex.from_frame(test).isin(pd.MultiIndex.from_frame(train))
    unseen = truth.loc[~matches]
    return {
        "matching_holdout_rows": int(matches.sum()),
        "unmatched_holdout_rows": len(unseen),
        "unmatched_metrics": (
            metrics(unseen, scores[~matches], threshold)
            if unseen.nunique() == 2 else None
        ),
    }


def save_tables(folder: Path, selection: Selection, table: pd.DataFrame,
                summary: dict, risk: pd.DataFrame, features, target) -> None:
    """Keep figures, model choices, run metadata and metrics from the same run."""
    selection.details.to_csv(folder / "fold_metrics.csv", index=False)
    selection.summary.to_csv(folder / "cross_validation_results.csv", index=False)
    selection.curve.to_csv(folder / "threshold_search.csv", index=False)
    table.to_csv(folder / "model_comparison.csv", index=False)
    segments = risk.groupby("risk").agg(
        customers=("churn", "size"),
        churners=("churn", "sum"),
        observed_rate=("churn", "mean"),
        mean_probability=("probability", "mean"),
    )
    segments.sort_values("mean_probability").to_csv(folder / "risk_segments.csv")
    packages = [
        "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "numpy",
        "pandas", "shap", "joblib", "matplotlib", "scipy", "threadpoolctl",
    ]
    write_json(folder / "best_model_summary.json", summary)
    write_json(folder / "metrics.json", {
        "seed": SEED,
        "folds": FOLDS,
        "train_size": len(target) - len(risk),
        "test_size": len(risk),
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "missing": features.isna().sum().to_dict(),
        "classes": target.value_counts().to_dict(),
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in packages},
        "holdout_at_0.5": table.to_dict("records"),
        "selected": summary,
    })


def _build(workspace: Path) -> None:
    """Prepare all outputs in isolation so training errors preserve the prior run."""
    folder = workspace / RESULTS.name
    figures = folder / "figures"
    features, target = load_data()
    x, test, y, truth = split_data(features, target)
    logging.info("Validated %d customers. Training on %d", len(target), len(y))
    explore(x, y, figures)
    selection = select(x, y)

    table, probabilities = evaluate_finalists(selection, x, y, test, truth)
    winner = selection.winner
    p = probabilities[winner]
    summary = selected_summary(selection, table, truth, p)
    summary["profile_sensitivity"] = profile_sensitivity(
        x, test, truth, p, selection.threshold
    )
    risk = decisions(p, selection.threshold).assign(churn=truth.to_numpy())
    save_tables(folder, selection, table, summary, risk, features, target)
    comparison_plots(selection, table, truth, probabilities, figures)
    decision_plots(selection, truth, p, figures)

    logging.info("Computing native, permutation and SHAP explanations")
    explain(selection, x, test, truth, folder)
    save_model(selection.finalists[winner], selection.threshold, winner,
               workspace / MODEL.relative_to(ROOT))
    logging.info("Selected holdout results %s", summary["test"])


def _publish(workspace: Path) -> None:
    """Restore earlier files if an output is locked during replacement."""
    replaced = []
    try:
        for folder in (RESULTS, MODEL.parent):
            for staged in sorted((workspace / folder.name).rglob("*")):
                if not staged.is_file():
                    continue
                relative = staged.relative_to(workspace)
                destination = ROOT / relative
                backup = workspace / "previous" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    copy2(destination, backup)
                staged.replace(destination)
                replaced.append((staged, destination, backup))
    except OSError:
        for staged, destination, backup in reversed(replaced):
            if backup.exists():
                backup.replace(destination)
            else:
                destination.replace(staged)
        raise


def run() -> None:
    """Complete all calculations before replacing individual output files."""
    style()
    with TemporaryDirectory(dir=ROOT, prefix=".churn-") as directory:
        workspace = Path(directory)
        with threadpool_limits(limits=1):
            _build(workspace)
        _publish(workspace)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Experiment failed. {exc}") from exc
