"""Validate the simulation and build leakage-free, repeatable splits."""

import csv
from hashlib import sha256
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

SEED = 42
LABELS = ("stable", "unstable")
TAU = ["tau1", "tau2", "tau3", "tau4"]
POWER = ["p2", "p3", "p4"]
GAMMA = ["g1", "g2", "g3", "g4"]
FEATURES = TAU + POWER + GAMMA
SOURCE = FEATURES + ["p1", "stab", "stabf"]
TOLERANCE = 1e-9
Split = tuple[np.ndarray, np.ndarray]


def read_csv(data: bytes) -> pd.DataFrame:
    """Reject ragged rows and repeated names before pandas can reinterpret them."""
    rows = csv.reader(StringIO(data.decode("utf-8-sig")), strict=True)
    try:
        names = next(rows, [])
        if not names or any(not name.strip() for name in names) or len(names) != len(set(names)):
            raise ValueError("CSV needs a nonempty header with unique column names.")
        records = []
        for row in rows:
            if len(row) != len(names):
                raise ValueError(f"CSV line {rows.line_num} needs {len(names)} fields.")
            records.append(row)
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV on line {rows.line_num}: {exc}") from exc
    return pd.DataFrame(records, columns=names)


def _check_columns(frame: pd.DataFrame, required: list[str], optional: tuple = ()) -> None:
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Provide at least one row with unique field names.")
    missing = set(required) - set(frame)
    extra = set(frame) - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"Missing fields {sorted(missing)}, unexpected fields {sorted(extra)}.")


def _numbers(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.isna().any().any() or frame.eq("").any().any():
        raise ValueError("Missing numeric values are not allowed.")
    for field in frame:
        if pd.api.types.infer_dtype(frame[field]) not in {
            "integer", "floating", "mixed-integer-float", "string", "decimal"
        }:
            raise ValueError(f"{field} must be numeric.")
    try:
        values = frame.astype(float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"All inputs must be numeric ({exc}).") from exc
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("All numeric values must be finite.")
    return values


def _check_domain(values: pd.DataFrame) -> None:
    for fields, low, high in [(TAU, 0.5, 10), (POWER, -2, -0.5), (GAMMA, 0.05, 1)]:
        for field in fields:
            bad = ~values[field].between(low - TOLERANCE, high + TOLERANCE)
            if bad.any():
                raise ValueError(f"{field} outside [{low}, {high}] in {bad.sum()} row(s).")
    if "p1" in values:
        bad = (values.p1 <= 0) | ((values.p1 + values[POWER].sum(axis=1)).abs() > TOLERANCE)
        if bad.any():
            raise ValueError(f"p1 must equal -(p2 + p3 + p4). Found {bad.sum()} imbalance(s).")


def prediction_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept optional balanced producer power and return only ordered predictors."""
    _check_columns(frame, FEATURES, ("p1",))
    values = _numbers(frame)
    _check_domain(values)
    return values[FEATURES]


def dataset(data: bytes) -> tuple[pd.DataFrame, pd.Series, dict]:
    frame = read_csv(data)
    _check_columns(frame, SOURCE)
    if len(frame) != 10_000:
        raise ValueError(f"Expected 10000 original rows, got {len(frame)}.")
    if set(frame.stabf) != set(LABELS):
        raise ValueError("stabf must contain both stable and unstable, with no other labels.")
    values = _numbers(frame.drop(columns="stabf"))
    _check_domain(values)
    X = values[FEATURES]
    y = frame.stabf.eq("unstable").astype(int)
    groups = X.groupby(FEATURES, sort=False).ngroup()
    if y.groupby(groups).nunique().max() > 1:
        raise ValueError("Conflicting labels for identical predictors.")
    mismatch = values.stab.gt(0).ne(y)
    if mismatch.any():
        raise ValueError(f"stab sign disagrees with stabf for {mismatch.sum()} row(s).")
    audit = {
        "sha256": sha256(data).hexdigest(),
        "rows": len(X),
        "duplicate_groups": int((groups.value_counts() > 1).sum()),
        "duplicate_rows_beyond_first": int(X.duplicated().sum()),
        "missing_values": 0,
        "nonfinite_values": 0,
        "domain_violations": 0,
        "label_disagreements": int(mismatch.sum()),
        "max_abs_power_residual": float((values.p1 + values[POWER].sum(axis=1)).abs().max()),
        "absolute_tolerance": TOLERANCE,
    }
    return X, y, audit


def folds(X: pd.DataFrame, y: pd.Series) -> list[Split]:
    """Return positional indices, keeping any identical configurations together."""
    if X.duplicated().any():
        groups = X.groupby(FEATURES, sort=False).ngroup()
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        return list(splitter.split(X, y, groups))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(X, y))


def holdout(X: pd.DataFrame, y: pd.Series) -> Split:
    if X.duplicated().any():
        return min(folds(X, y), key=lambda pair: abs(len(pair[1]) - 0.2 * len(X)))
    train, test = train_test_split(
        np.arange(len(X)), test_size=0.2, random_state=SEED, stratify=y
    )
    return train, test
