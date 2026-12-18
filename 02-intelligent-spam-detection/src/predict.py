"""Classify a single SMS or a UTF-8 CSV with a message column."""

import argparse
import csv
import json
import unicodedata
from pathlib import Path

from .artifact import load
from .data_loader import normalize
from .evaluate import infer

MAX_LENGTH = 10_000
MAX_ROWS = 10_000


def validate_message(text):
    if not isinstance(text, str) or not normalize(text):
        raise ValueError("Expected a non-empty text message.")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"Message exceeds {MAX_LENGTH} characters.")
    if any(
        unicodedata.category(ch) in {"Cc", "Cs"} and ch not in "\t\r\n" for ch in text
    ):
        raise ValueError("Invalid control character in message.")
    if all(unicodedata.category(ch) == "Cf" or ch.isspace() for ch in text):
        raise ValueError("Message contains only invisible characters.")
    return text


def predict(model, messages):
    texts = [validate_message(text) for text in messages]
    if not texts:
        raise ValueError("No messages to predict.")
    labels, probs = infer(*model, texts)
    rows = []
    for i, label in enumerate(labels):
        row = {"classification": "spam" if label else "legitimate"}
        if probs is not None:
            row["spam_probability"] = round(float(probs[i]), 6)
        rows.append(row)
    return rows


def read_csv(path):
    if path.stat().st_size > 10_000_000:
        raise ValueError("CSV exceeds 10 MB.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if header.count("message") != 1:
            raise ValueError("CSV requires exactly one 'message' column.")
        column = header.index("message")
        messages = []
        for index, row in enumerate(reader, 1):
            if index > MAX_ROWS:
                raise ValueError(f"CSV exceeds {MAX_ROWS} messages.")
            if len(row) != len(header):
                raise ValueError(f"Wrong number of columns in record {index}.")
            try:
                messages.append(validate_message(row[column]))
            except ValueError as exc:
                raise ValueError(f"Record {index}: {exc}") from exc
    if not messages:
        raise ValueError("CSV has no data rows.")
    return messages


def batch(model, source, output):
    if output.suffix.lower() != ".csv":
        raise ValueError("Output must be a new .csv file.")
    messages = read_csv(source)
    results = []
    for offset in range(0, len(messages), 128):
        results.extend(predict(model, messages[offset : offset + 128]))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting the input or an earlier result.
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["record", *results[0]])
        writer.writeheader()
        for i, result in enumerate(results, 1):
            writer.writerow({"record": i, **result})
    return len(results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--message")
    inputs.add_argument("--csv", type=Path)
    parser.add_argument(
        "--output", type=Path, help="New CSV path for batch predictions"
    )
    args = parser.parse_args(argv)
    if bool(args.csv) != bool(args.output):
        parser.error("--csv and --output must be used together.")
    try:
        model = load()
        if args.csv:
            count = batch(model, args.csv, args.output)
            print(f"Wrote {count} predictions to {args.output}")
        else:
            print(json.dumps(predict(model, [args.message])[0]))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
