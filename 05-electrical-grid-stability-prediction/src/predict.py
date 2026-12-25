"""Predict one JSON configuration or a CSV batch with the trusted local model."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .artifact import load_trusted
from .data import prediction_inputs, read_csv
from .modeling import probabilities


def predict(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    X = prediction_inputs(frame)
    with threadpool_limits(limits=1):
        scores = probabilities(bundle["pipeline"], X)
    labels = [bundle["labels"][int(p >= bundle["threshold"])] for p in scores]
    return pd.DataFrame({"probability_unstable": scores, "label": labels}, index=X.index)


def _unique(pairs: list[tuple]) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate fields in JSON input.")
    return dict(pairs)


def single(text: str) -> pd.DataFrame:
    row = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(row, dict) or any(type(v) not in (float, int) for v in row.values()):
        raise ValueError("Expected one JSON object with numeric fields.")
    return pd.DataFrame([row])


def main() -> None:
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--single", type=Path, help="JSON file containing one object.")
    group.add_argument("--batch", type=Path, help="CSV with column names in its first row.")
    args = parser.parse_args()
    try:
        if args.single:
            frame = single(args.single.read_text(encoding="utf-8-sig"))
        else:
            frame = read_csv(args.batch.read_bytes())
        result = predict(frame, load_trusted())
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.single:
        print(json.dumps(result.iloc[0].to_dict()))
    else:
        print(result.to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()
