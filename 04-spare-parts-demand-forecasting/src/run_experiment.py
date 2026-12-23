"""Reproduce the experiment locally or analyze a compatible private panel."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import LOCAL, MODEL, RESULTS, SEED, SIMULATED
from .data import generate, load_history
from .features import make_features, split_dates
from .inventory import compare_policies
from .train import backtest
from .visualization import draw_figures


def describe(panel: pd.DataFrame) -> dict:
    grouped = panel.groupby("part_id")
    return {
        "rows": len(panel), "weeks": panel.date.nunique(), "parts": panel.part_id.nunique(),
        "zero_rows": int(panel.demand.eq(0).sum()), "units": int(panel.demand.sum()),
        "by_part": {
            part: {
                "lead_weeks": int(rows.lead_weeks.iloc[0]), "mean": float(rows.demand.mean()),
                "peak": int(rows.demand.max()), "zero_pct": float(rows.demand.eq(0).mean() * 100),
            } for part, rows in grouped
        },
    }


def run(csv_path: Path | None = None, missing_zero: bool = False) -> dict:
    if csv_path is None:
        generate()
        source, path, output, model_path = "simulated", SIMULATED, RESULTS, MODEL
    else:
        source, path, output, model_path = "imported", csv_path, LOCAL / "results", LOCAL / MODEL.name
    panel, audit = load_history(path, missing_zero=missing_zero)
    splits = split_dates(panel)
    report, scored, sigma, model = backtest(make_features(panel), splits)
    pretest = panel[panel.date < splits["test"][0]]
    averages = pretest.groupby("part_id").demand.mean()
    report.update({
        "source": source, "seed": SEED, "data": {**describe(panel), **audit},
        "validation_error_sd": sigma,
        "inventory": compare_policies(scored, averages, sigma, report["selected"]),
    })
    model_path.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    draw_figures(panel, scored, report, output / "figures")
    joblib.dump({"source": source, "history": panel, "model": model, "sigma": sigma},
                model_path, compress=3)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use a private weekly panel")
    parser.add_argument("--missing-zero", action="store_true",
                        help="Treat absent part-weeks and blank counts as zero")
    args = parser.parse_args()
    try:
        report = run(args.csv, args.missing_zero)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    selected = report["selected"]
    print(f"{report['source']} | selected {selected} | test metrics")
    print(json.dumps(report["methods"][selected]["test"], indent=2))
    print(json.dumps(report["inventory"], indent=2))


if __name__ == "__main__":
    main()
