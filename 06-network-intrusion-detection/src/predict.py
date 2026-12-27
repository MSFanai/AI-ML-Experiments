"""Single-flow JSON and ordered CSV scoring with the trusted local model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .artifact import load_bundle
from .config import THREADS
from .schema import FEATURES, NUMERIC, check_columns, validate


def json_object(pairs):
    check_columns([k for k, _ in pairs])
    return dict(pairs)


def read_flows(path, single):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if single:
            row = json.load(stream, object_pairs_hook=json_object)
            if not isinstance(row, dict):
                raise ValueError("Expected one JSON object")
            frame = pd.DataFrame([row])
        else:
            reader = csv.reader(stream, strict=True)
            check_columns(next(reader, []))
            rows = []
            for i, values in enumerate(reader, 1):
                if len(values) != len(FEATURES):
                    raise ValueError(f"CSV record {i} needs {len(FEATURES)} fields")
                rows.append(values)
            frame = pd.DataFrame(rows, columns=FEATURES)
            for col in NUMERIC:
                try:
                    frame[col] = pd.to_numeric(frame[col], errors="raise")
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid number in {col}: {exc}") from exc
    validate(frame, inference=True)
    return frame


def predict(frame, bundle):
    with threadpool_limits(limits=THREADS):
        scores = bundle["model"].predict_proba(frame)[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model score")
    threshold = bundle["threshold"]
    return pd.DataFrame({"row": np.arange(1, len(frame) + 1), "intrusion_score": scores,
                         "threshold": threshold, "predicted_class": (scores >= threshold).astype(int)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--json", type=Path)
    inputs.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        frame = read_flows(args.json or args.csv, args.json is not None)
        result = predict(frame, load_bundle())
        if args.output:
            # Exclusive creation also protects aliases and hard links to the input.
            result.to_csv(args.output, index=False, mode="x")
        elif args.json:
            print(json.dumps(result.to_dict("records")[0], allow_nan=False))
        else:
            print(result.to_csv(index=False), end="")
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
