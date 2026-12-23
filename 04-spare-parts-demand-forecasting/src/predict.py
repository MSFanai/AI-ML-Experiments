"""Forecast the next Monday for one part or a list of known parts."""

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import LOCAL, MODEL
from .data import read_csv
from .features import make_features
from .inventory import plan


def forecast(bundle: dict, parts: list[str]) -> pd.DataFrame:
    history = bundle["history"]
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("Request unique part IDs")
    future = history[history.date == history.date.max()].copy()
    if set(parts) - set(future.part_id):
        raise ValueError("Unknown part ID in request")
    future["date"] += pd.Timedelta(weeks=1)
    future["demand"] = np.nan
    features = make_features(pd.concat([history, future], ignore_index=True))
    latest = features[features.date == future.date.iloc[0]]
    rates = bundle["model"].predict(latest)
    records = []
    for row, rate in zip(latest.itertuples(), rates):
        part = row.part_id
        records.append({
            "source": bundle["source"], "date": row.date.date(), "part_id": part,
            "forecast": rate, "lead_weeks": row.lead_weeks,
            **plan(rate, row.lead_weeks, bundle["sigma"][part]),
        })
    return pd.DataFrame(records).set_index("part_id").loc[parts].reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--part")
    group.add_argument("--csv", type=Path, help="One part_id column")
    parser.add_argument("--imported", action="store_true", help="Use the local CSV-trained model")
    parser.add_argument("--output", type=Path, help="Write CSV to a new file")
    args = parser.parse_args()
    path = LOCAL / "weekly.joblib" if args.imported else MODEL
    try:
        if not path.exists():
            raise ValueError("Train this model first with python -m src.run_experiment")
        parts = read_csv(args.csv, ["part_id"]).part_id.tolist() if args.csv else [args.part]
        result = forecast(joblib.load(path), parts)
        result.to_csv(args.output or sys.stdout, mode="x" if args.output else "w",
                      index=False, float_format="%.4f", lineterminator="\n")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
