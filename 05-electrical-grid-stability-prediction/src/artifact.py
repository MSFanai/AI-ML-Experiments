"""Persist pipelines made locally by this experiment."""

import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .data import FEATURES, LABELS
from .fetch import ROOT
from .modeling import THRESHOLD

MODEL = ROOT / "models" / "grid.joblib"


def versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "matplotlib")
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def save(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": model, "features": FEATURES, "labels": LABELS,
        "versions": versions(), "threshold": THRESHOLD,
    }
    joblib.dump(bundle, path, compress=3)
    path.with_suffix(".sha256").write_text(sha256(path.read_bytes()).hexdigest(), encoding="ascii")


def load_trusted(path: Path = MODEL) -> dict:
    """Only use with locally trained files. The checksum detects accidental changes."""
    if not path.is_file() or not path.with_suffix(".sha256").is_file():
        raise ValueError("Local model missing. Run python -m src.train first.")
    expected = path.with_suffix(".sha256").read_text(encoding="ascii")
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Model checksum mismatch. Retrain locally.")
    bundle = joblib.load(path)
    if (bundle["features"] != FEATURES or bundle["labels"] != LABELS
            or bundle["threshold"] != THRESHOLD or bundle["versions"] != versions()):
        raise ValueError("Model schema or package versions changed. Retrain locally.")
    return bundle
