"""Local-only persistence. Checksums detect damage, not a malicious producer."""

import platform
from importlib.metadata import version

import joblib

from .config import MODELS, SOURCE, checksum, read_json, write_json


def versions():
    packages = ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "threadpoolctl")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def save(models, metadata, directory=MODELS):
    directory.mkdir(exist_ok=True, parents=True)
    binary = directory / "pipelines.joblib"
    temp = binary.with_suffix(".tmp")
    joblib.dump(models, temp, compress=3)
    temp.replace(binary)
    manifest = {
        **metadata, "source": SOURCE, "versions": versions(),
        "sha256": checksum(binary), "bytes": binary.stat().st_size,
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def load(directory=MODELS):
    binary = directory / "pipelines.joblib"
    manifest = directory / "manifest.json"
    if not binary.exists() or not manifest.exists():
        raise FileNotFoundError("Missing local model. Run python -m src.train")
    info = read_json(manifest)
    if info["source"] != SOURCE or info["versions"] != versions():
        raise ValueError("Dataset or environment changed. Retrain the model")
    if checksum(binary) != info["sha256"]:
        raise ValueError("Model checksum mismatch. Retrain locally")
    # Never pass downloaded files to joblib, even with a matching manifest.
    return joblib.load(binary), info
