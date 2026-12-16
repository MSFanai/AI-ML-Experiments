"""Local command-line prediction for one JSON record or a CSV batch."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from .artifact import load_model, predict


def _unique_fields(pairs: list[tuple]) -> dict:
    """Prevent a later JSON key from silently replacing an earlier value."""
    record = {}
    for field, value in pairs:
        if field in record:
            raise ValueError(f"Duplicate JSON field {field}")
        record[field] = value
    return record


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


def read_customer(path: Path) -> pd.DataFrame:
    """Accept a single flat JSON object, including a possible null charge."""
    record = json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_constant,
    )
    if not isinstance(record, dict):
        raise ValueError("Expected a single JSON object")
    if any(isinstance(value, (dict, list)) for value in record.values()):
        raise ValueError("Customer fields must contain individual values")
    return pd.DataFrame([record])


def read_batch(path: Path) -> pd.DataFrame:
    """Preserve IDs and catch duplicate headers and shifted fields before scoring."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header):
            raise ValueError("Expected a nonempty CSV header with unique fields")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Wrong field count on CSV line {reader.line_num}")
            rows.append(row)
    return pd.DataFrame(rows, columns=header)


def export_csv(result: pd.DataFrame, output: Path | None) -> None:
    """Prevent spreadsheet interpretation of IDs and preserve existing files."""
    if "customerID" in result:
        ids = result.customerID.astype(str).str.lstrip()
        if ids.str.startswith(("=", "+", "-", "@")).any():
            raise ValueError("A customerID starts with an unsafe spreadsheet character")
    if output is None:
        print(result.to_csv(index=False, lineterminator="\n"), end="")
    else:
        result.to_csv(output, index=False, mode="x", compression=None)


def main() -> None:
    """Score records with the trained local model and return concise input errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", type=Path, help="File containing one JSON object")
    source.add_argument("--csv", type=Path, help="CSV containing the 19 input fields")
    parser.add_argument("--output", type=Path, help="New CSV path or omit to print")
    args = parser.parse_args()
    try:
        frame = read_customer(args.json) if args.json else read_batch(args.csv)
        result = predict(frame, load_model())
        if args.json and args.output is None:
            print(json.dumps(result.to_dict("records"), indent=2, allow_nan=False))
        else:
            export_csv(result, args.output)
    except (ValueError, OSError, TypeError, EOFError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
