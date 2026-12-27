"""Versioned local model format. Never deserialize an untrusted joblib file."""
import platform
from importlib.metadata import version

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from .config import BUNDLE, ROOT, VERSION
from .schema import CATEGORICAL, FEATURES


def versions():
    packages = ("scikit-learn", "numpy", "pandas", "joblib", "scipy", "threadpoolctl", "matplotlib")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def contract():
    return {"version": VERSION, "features": FEATURES, "categorical": CATEGORICAL,
            "classes": [0, 1], "versions": versions()}


def save(model, threshold, metadata, path=ROOT / BUNDLE):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    joblib.dump({**contract(), "model": model, "threshold": threshold, "metadata": metadata},
                temp, compress=3)
    temp.replace(path)


def load_bundle(path=ROOT / BUNDLE):
    if not path.is_file():
        raise FileNotFoundError("Missing local bundle. Run python -m src.train first.")
    try:
        bundle = joblib.load(path)
        model = bundle["model"]
        threshold = bundle["threshold"]
        if (any(bundle.get(k) != v for k, v in contract().items())
                or not isinstance(model, Pipeline) or not isinstance(bundle["metadata"], dict)
                or list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]
                or type(threshold) is not float or not 0 <= threshold <= np.nextafter(1., 2.)):
            raise ValueError("Incompatible model or schema")
    except Exception as exc:
        raise ValueError("Incompatible or damaged bundle. Regenerate with python -m src.train.") from exc
    return bundle
