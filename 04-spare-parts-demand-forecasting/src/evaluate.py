"""Forecast errors in weekly units and aggregate percentage terms."""

import numpy as np


def metrics(actual, forecast) -> dict:
    y, p = (np.asarray(v, dtype=float) for v in (actual, forecast))
    if y.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Expected matching nonempty vectors")
    if not np.isfinite([y, p]).all() or min(y.min(), p.min()) < 0:
        raise ValueError("Demand and forecasts must be finite and nonnegative")
    errors = p - y
    total = y.sum()
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "wape_pct": float(100 * np.abs(errors).sum() / total) if total else None,
        "bias": float(errors.mean()),
    }
