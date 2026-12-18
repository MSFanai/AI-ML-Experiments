"""Local model storage. Integrity checks do not establish trust."""

import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from .config import MODEL


def versions():
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def save(pipeline, calibrator, metadata, path=MODEL):
    buffer = io.BytesIO()
    joblib.dump((pipeline, calibrator), buffer, compress=3)
    data = buffer.getvalue()
    manifest = dict(
        metadata, sha256=hashlib.sha256(data).hexdigest(), versions=versions()
    )
    write_atomic(path, data)
    write_atomic(path.with_suffix(".json"), json.dumps(manifest, indent=2).encode())


def load(path=MODEL):
    """Only call on trusted artifacts produced by this project."""
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise ValueError("Missing model or metadata. Run python -m src.run_experiment.")
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not {"sha256", "versions"} <= manifest.keys():
        raise ValueError("Invalid model metadata. Retrain before predicting.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
        raise ValueError("Model checksum mismatch. Retrain before predicting.")
    if manifest.get("versions") != versions():
        raise ValueError("Model environment differs. Retrain in this environment.")
    return joblib.load(io.BytesIO(data))
