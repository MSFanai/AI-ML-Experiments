"""Strict numeric inputs shared by source validation and inference."""
import csv
import json
import math
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from .config import COLUMNS, FEATURES


def number(value):
    if type(value) not in (int, float, str, Decimal) or "_" in str(value):
        raise ValueError("Expected numeric fields.")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Invalid number.") from None
    if not math.isfinite(result):
        raise ValueError("Nonfinite value.")
    if result == 0 and value not in (0, "0", "0.0") and Decimal(value) != 0:
        raise ValueError("Number too small to represent.")
    return result


def read_csv(path, *, source=False):
    expected = COLUMNS if source else FEATURES
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) != len(expected) or set(header) != set(expected):
            raise ValueError("Missing, duplicate or unexpected CSV columns.")
        if source and header != expected:
            raise ValueError("Incorrect source column order.")
        amount = header.index("Amount")

        def rows():
            for i, row in enumerate(reader, 1):
                try:
                    if len(row) != len(expected):
                        raise ValueError
                    values = tuple(map(number, row))
                    if values[amount] < 0 or (source and values[0] < 0):
                        raise ValueError
                    if source and Decimal(row[-1]) not in (0, 1):
                        raise ValueError
                except (ValueError, InvalidOperation):
                    raise ValueError(f"Invalid CSV data row {i}.") from None
                yield values

        # Stream directly into a dense array without retaining Python row objects.
        matrix = np.fromiter(rows(), dtype=(np.float64, len(header)))
    if not len(matrix):
        raise ValueError("CSV contains no transactions.")
    frame = pd.DataFrame(matrix, columns=header)
    if source:
        frame["Class"] = frame["Class"].astype("int8")
        return frame
    return frame[FEATURES]


def read_json(path):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate JSON field.")
        return dict(pairs)

    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
                         parse_float=Decimal)
    except (json.JSONDecodeError, RecursionError, InvalidOperation):
        raise ValueError("Malformed JSON.") from None
    if not isinstance(obj, dict) or set(obj) != set(FEATURES):
        raise ValueError("Expected exactly V1 through V28 and Amount.")
    if any(type(v) not in (int, float, Decimal) for v in obj.values()):
        raise ValueError("Expected JSON numbers only.")
    values = [number(obj[k]) for k in FEATURES]
    if values[-1] < 0:
        raise ValueError("Amount must be nonnegative.")
    return pd.DataFrame([values], columns=FEATURES)
