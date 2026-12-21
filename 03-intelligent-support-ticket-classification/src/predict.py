"""Single and batch routing with an explicit manual-review fallback."""

import argparse
import csv
import json
from pathlib import Path

from .artifacts import load
from .preprocessing import normalize
from .routing import accepted, decisions


def predict(messages, bundle=None):
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("Supply a nonempty list of messages")
    for i, message in enumerate(messages, 1):
        try:
            normalize(message)
        except ValueError as exc:
            raise ValueError(f"Ticket {i} invalid. {exc}") from exc
    models, info = load() if bundle is None else bundle
    output = decisions(models, messages, info["intent_to_category"])
    keep = accepted(output, info["review_validation"]["threshold"])
    rows = []
    for i, ok in enumerate(keep):
        category = str(output["category"][i])
        reason = "" if ok else "low confidence"
        if not output["consistent"][i]:
            reason = "inconsistent labels"
        rows.append({
            "category": category, "intent": str(output["intent"][i]),
            "category_confidence": round(float(output["category_confidence"][i]), 6),
            "intent_confidence": round(float(output["intent_confidence"][i]), 6),
            "manual_review": not ok, "reason": reason,
            "route": f"{category.title()} support" if ok else "Manual review",
        })
    return rows


def predict_one(message, bundle=None):
    return predict([message], bundle)[0]


def batch(source, destination, bundle=None):
    """Validate the entire input before writing. Never echo customer fields."""
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if "message" not in header or len(set(header)) != len(header) or "" in header:
            raise ValueError("Expected unique column names including message")
        index = header.index("message")
        messages = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Invalid column count near line {reader.line_num}")
            messages.append(row[index])
    rows = predict(messages, bundle)
    with Path(destination).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["row", *rows[0]])
        writer.writeheader()
        writer.writerows(dict(row=i, **entry) for i, entry in enumerate(rows, 1))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--message")
    inputs.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.csv:
            if not args.output:
                parser.error("--csv requires --output (a new file)")
            print(f"Wrote {batch(args.csv, args.output)} predictions")
        elif args.output:
            parser.error("--output requires --csv")
        else:
            print(json.dumps(predict_one(args.message), indent=2))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
