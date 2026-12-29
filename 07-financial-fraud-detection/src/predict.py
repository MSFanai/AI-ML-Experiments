"""Local review decisions for a JSON object or CSV batch."""
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

from threadpoolctl import threadpool_limits

from .config import MODEL
from .persistence import atomic, load_model
from .pipelines import scores
from .schema import read_csv, read_json
from .selection import decide


def predict(frame, path=MODEL):
    model, info = load_model(path)
    rule = info["rule"]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            values = scores(model, frame)
        except (ValueError, RuntimeWarning, OverflowError):
            raise ValueError("Unable to score inputs. Check numeric ranges.") from None
    flags = decide(values, rule)
    return [dict(row=i, fraud_score=float(value), **rule, predicted_class=int(flag),
                 review=bool(flag)) for i, (value, flag) in enumerate(zip(values, flags), 1)]


def batch(source, output, model_path=MODEL):
    if output.suffix.lower() != ".csv":
        raise ValueError("Choose a new CSV output.")
    if output.exists() or output.is_symlink() or output.resolve() == source.resolve():
        raise ValueError("Output already exists. Choose a new CSV filename.")
    rows = predict(read_csv(source), model_path)
    with atomic(output, replace=False) as tmp:
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--json", type=Path)
    inputs.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if bool(args.csv) != bool(args.output):
        parser.error("--output is required only for --csv.")
    try:
        if args.json:
            print(json.dumps(predict(read_json(args.json))[0], allow_nan=False))
        else:
            print(f"Wrote {batch(args.csv, args.output)} review decisions.")
    except (OSError, csv.Error, UnicodeError):
        print("Could not read input or create output. Check paths and CSV format.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
