"""Atomic local writes and a versioned, trusted-only joblib bundle."""
import hashlib
import io
import json
import os
import platform
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .config import BUDGET, FEATURES, GRID, MODEL, SCALE, SEED
from .selection import decide


def versions():
    libraries = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
                 "matplotlib")
    return {"python": platform.python_version(), **{k: version(k) for k in libraries}}


@contextmanager
def atomic(path, *, replace=True):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        yield tmp
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_report(report, path):
    content = json.dumps(report, indent=2, allow_nan=False)
    with atomic(path) as tmp:
        tmp.write_text(content + "\n", encoding="utf-8")


def metadata(name, rule):
    return dict(format=1, selected=name, versions=versions(), seed=SEED, features=FEATURES,
                labels=[0, 1], rule=rule, budget=BUDGET, denominator=SCALE, comparison=">=")


def save_model(model, name, rule, path=MODEL):
    decide([], rule)
    header = json.dumps(metadata(name, rule), allow_nan=False).encode() + b"\n"
    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3)
    body = header + buffer.getvalue()
    with atomic(path) as tmp:
        tmp.write_bytes(hashlib.sha256(body).digest() + body)


def load_model(path=MODEL):
    """Check accidental damage and versions before unpickling a trusted local file."""
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing local model. Run python -m src.train.")
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw[32:]).digest() != raw[:32]:
            raise ValueError
        header, payload = raw[32:].split(b"\n", 1)
        info = json.loads(header)
        name, rule = info["selected"], info["rule"]
        if name not in GRID or name == "Prior" or info != metadata(name, rule):
            raise ValueError
        decide([], rule)
        model = joblib.load(io.BytesIO(payload))
        if not isinstance(model, Pipeline) or list(model.classes_) != info["labels"]:
            raise ValueError
        check_is_fitted(model)
        if list(model.feature_names_in_) != FEATURES:
            raise ValueError
    except Exception:
        raise ValueError("Corrupt or incompatible model. Run python -m src.train.") from None
    return model, info
