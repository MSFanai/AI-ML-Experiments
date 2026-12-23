"""Build one-week-ahead features from a validated weekly panel."""

import numpy as np
import pandas as pd

from .config import FOLD, FOLDS, MIN_WEEKS, YEAR


def sba(series: pd.Series, alpha: float) -> list[float]:
    """Syntetos-Boylan adjustment to Croston's size / interval estimate."""
    if not 0 < alpha < 1:
        raise ValueError("Smoothing must be between zero and one")
    size = interval = elapsed = 0
    forecasts = []
    for actual in series:
        # Emit the forecast before observing the current week.
        forecasts.append((1 - alpha / 2) * size / interval if interval else 0.0)
        elapsed += 1
        if actual > 0:
            if interval == 0:
                size, interval = actual, elapsed
            else:
                size += alpha * (actual - size)
                interval += alpha * (elapsed - interval)
            elapsed = 0
    return forecasts


ALPHAS = (0.05, 0.1, 0.2)


def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute causal features for all origins, including an optional future row."""
    data = panel.sort_values(["part_id", "date"]).copy()
    demand = data.groupby("part_id").demand
    for lag in (1, 2, 4, YEAR):
        data[f"lag_{lag}"] = demand.shift(lag)
    prior = data.groupby("part_id").lag_1
    data["average"] = prior.transform(lambda x: x.expanding().mean())
    for width in (4, 13, YEAR):
        data[f"mean_{width}"] = prior.transform(lambda x: x.rolling(width).mean())
    data["std_13"] = prior.transform(lambda x: x.rolling(13).std())
    data["frequency"] = prior.transform(lambda x: x.gt(0).rolling(YEAR).mean())
    for alpha in ALPHAS:
        data[f"sba_{alpha}"] = demand.transform(sba, alpha=alpha)
    phase = 2 * np.pi * (data.date - data.date.min()).dt.days / (7 * YEAR)
    data["sin"] = np.sin(phase)
    data["cos"] = np.cos(phase)
    return data.dropna(subset=["lag_52"]).sort_values(["date", "part_id"], ignore_index=True)


def split_dates(panel: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    if len(dates) < MIN_WEEKS:
        raise ValueError(f"Need at least {MIN_WEEKS} weeks")
    return {"train": dates[:-2 * YEAR], "validation": dates[-2 * YEAR:-YEAR], "test": dates[-YEAR:]}


def rolling_origins(train_dates: pd.DatetimeIndex):
    """Expanding fits and consecutive non-overlapping evaluation blocks."""
    for start in range(len(train_dates) - FOLDS * FOLD, len(train_dates), FOLD):
        yield train_dates[:start], train_dates[start:start + FOLD]
