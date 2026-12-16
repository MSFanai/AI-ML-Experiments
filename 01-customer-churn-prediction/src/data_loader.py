"""Validate the source snapshot and enforce the same contract at inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ADDONS, CATEGORIES, DATA, FEATURES, NUMERIC, SEED


def _validate_ids(values: pd.Series) -> None:
    """Accept single-line text or integer IDs without losing leading zeroes."""
    for value in values:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            continue
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError("customerID must be nonblank text or an integer")


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed records and return ordered features without identifiers."""
    missing = set(FEATURES) - set(frame)
    extra = set(frame) - set(FEATURES) - {"customerID"}
    if frame.empty or not frame.columns.is_unique or missing or extra:
        raise ValueError(
            "Expected nonempty records with unique columns. "
            f"Missing {sorted(missing)}, unexpected {sorted(extra)}"
        )
    if "customerID" in frame:
        _validate_ids(frame.customerID)
    x = frame[FEATURES].copy()
    for col in [*NUMERIC, "SeniorCitizen"]:
        raw = x[col].replace(r"^\s*$", np.nan, regex=True)
        if raw.map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{col} requires a number, received a boolean")
        number = pd.to_numeric(raw, errors="coerce")
        invalid = number.isna() & raw.notna()
        if col != "TotalCharges":
            invalid |= number.isna()
        if (invalid.any() or not np.isfinite(number.dropna()).all()
                or number.lt(0).any()):
            raise ValueError(f"{col} requires finite, nonnegative numbers")
        if col in ("SeniorCitizen", "tenure") and (number % 1 != 0).any():
            raise ValueError(f"{col} requires integers")
        x[col] = number
    if (x.TotalCharges.isna() & x.tenure.ne(0)).any():
        raise ValueError("Blank TotalCharges is allowed only at zero tenure")
    for col, options in CATEGORIES.items():
        if not x[col].isin(options).all():
            raise ValueError(f"Invalid {col}. Allowed values are {options}")
    for col in ADDONS:
        if (x[col].eq("No internet service") != x.InternetService.eq("No")).any():
            raise ValueError(f"{col} conflicts with InternetService")
    if (x.MultipleLines.eq("No phone service") != x.PhoneService.eq("No")).any():
        raise ValueError("MultipleLines conflicts with PhoneService")
    return x


def load_data(path: Path = DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Read the expected IBM snapshot without learning statistics from it."""
    raw = pd.read_csv(path, keep_default_na=False, dtype={"customerID": str})
    if not isinstance(raw.index, pd.RangeIndex):
        raise ValueError("Unexpected extra fields in training records")
    if set(raw) != {*FEATURES, "customerID", "Churn"} or raw.shape != (7043, 21):
        raise ValueError("Expected the 7043 x 21 IBM Telco schema")
    if raw.duplicated().any() or not raw.customerID.str.strip().is_unique:
        raise ValueError("Duplicate customerID or duplicate record")
    y = raw.pop("Churn")
    if y.value_counts().to_dict() != {"No": 5174, "Yes": 1869}:
        raise ValueError("Unexpected Churn labels or class counts")
    return validate_features(raw), y.map({"Yes": 1, "No": 0}).astype(int)


def split_data(x: pd.DataFrame, y: pd.Series) -> tuple:
    """Reserve one stratified holdout before exploratory analysis."""
    return tuple(train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=y))
