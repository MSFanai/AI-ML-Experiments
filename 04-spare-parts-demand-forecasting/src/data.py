"""Generate illustrative demand or read a complete weekly panel."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MIN_WEEKS, SEED, SIMULATED, YEAR

COLUMNS = ["date", "part_id", "demand", "lead_weeks"]
# Family, order occurrence probability, mean extra units, seasonal amplitude,
# annual linear change as a fraction of initial intensity, supplier lead in weeks.
CATALOG = [
    ("FILTER", 1.00, 23, 0.48, 0.05, 1),
    ("BELT", 0.94, 11, 0.15, -0.06, 2),
    ("FUSE", 0.62, 4, 0.30, 0.03, 1),
    ("BEARING", 0.36, 7, 0.50, 0.00, 3),
    ("SEAL", 0.18, 3, 0.10, 0.08, 2),
    ("PUMP", 0.06, 1, 0.20, 0.00, 5),
]


def simulate(seed: int = SEED) -> pd.DataFrame:
    """Generate six 52-week years of synthetic, unconstrained demand."""
    rng = np.random.default_rng(seed)
    weeks = np.arange(6 * YEAR)
    dates = pd.date_range("2020-01-06", periods=len(weeks), freq="W-MON")
    parts = []
    for i, (name, prob, size, amplitude, growth, lead) in enumerate(CATALOG):
        for variant in (1, 2):
            seasonal = 1 + amplitude * np.sin(2 * np.pi * weeks / YEAR + i + variant)
            intensity = size * variant * seasonal * (1 + growth * weeks / YEAR)
            occurs = rng.random(len(weeks)) < prob
            # Occasional maintenance campaigns create larger orders.
            campaign = rng.random(len(weeks)) < 0.025
            units = occurs * (1 + rng.poisson(intensity * (1 + campaign)))
            parts.append(pd.DataFrame({
                "date": dates, "part_id": f"{name}-{variant:02d}",
                "demand": units, "lead_weeks": lead + variant - 1,
            }))
    return pd.concat(parts).sort_values(["date", "part_id"], ignore_index=True)


def read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    """Preserve identifiers and reject malformed records before inference."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        headers = next(reader, [])
        if sorted(headers) != sorted(columns):
            raise ValueError(f"Expected exactly these columns: {columns}")
        rows = list(reader)
    if not rows or any(len(row) != len(headers) for row in rows):
        raise ValueError("Expected nonempty CSV with complete records")
    table = pd.DataFrame(rows, columns=headers).apply(lambda col: col.str.strip())
    if not table.part_id.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}").all():
        raise ValueError("Invalid or missing part_id")
    return table[columns]


def load_history(path: Path, *, missing_zero: bool = False) -> tuple[pd.DataFrame, dict]:
    """Normalize keys, remove repeated records and audit missing demand."""
    table = read_csv(path, COLUMNS)
    if not table.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must use YYYY-MM-DD")
    table["date"] = pd.to_datetime(table.date, format="%Y-%m-%d")
    if not table.date.dt.weekday.eq(0).all():
        raise ValueError("Week starts must be Mondays")
    for column, low, high in [("lead_weeks", 1, YEAR), ("demand", 0, 10**9)]:
        values = table[column]
        if column == "demand" and missing_zero:
            values = values[values.ne("")]
        if not values.str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"Expected whole numbers in {column}, check missing values")
        numeric = pd.to_numeric(values)
        if not numeric.between(low, high).all():
            raise ValueError(f"{column} must be between {low} and {high}")
        table[column] = numeric

    keys = ["date", "part_id"]
    duplicates = int(table.duplicated().sum())
    table = table.drop_duplicates()
    if table.duplicated(keys).any():
        raise ValueError("Conflicting records for a part and week")
    grouped = table.groupby("part_id")
    if grouped.lead_weeks.nunique().max() != 1:
        raise ValueError("Each part requires a constant lead time")
    dates = pd.date_range(table.date.min(), table.date.max(), freq="W-MON")
    if len(dates) < MIN_WEEKS:
        raise ValueError(f"Need at least {MIN_WEEKS} weeks of history")
    leads = grouped.lead_weeks.first()
    index = pd.MultiIndex.from_product([dates, leads.index], names=keys)
    panel = table.set_index(keys).reindex(index).reset_index()
    missing = int(panel.demand.isna().sum())
    if missing and not missing_zero:
        raise ValueError("Missing part-weeks. Use --missing-zero only for known no-order weeks")
    panel["demand"] = panel.demand.fillna(0).astype("int64")
    panel["lead_weeks"] = panel.part_id.map(leads)
    return panel, {"duplicates_removed": duplicates, "zeros_imputed": missing}


def generate(path: Path = SIMULATED) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    simulate().to_csv(path, index=False, lineterminator="\n")


if __name__ == "__main__":
    generate()
    print("Generated simulated weekly history.")
