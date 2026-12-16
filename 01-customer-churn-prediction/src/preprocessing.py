"""Build fresh fold-local feature transformations and sampling steps."""

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CATEGORIES, NUMERIC, SEED


def build_pipeline(estimator, oversample: bool = False) -> Pipeline:
    """Keep complete records together when duplicating minority examples."""
    numeric = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler()
    )
    log_tenure = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()
    )
    column_transformer = ColumnTransformer([
        ("continuous", numeric, NUMERIC),
        ("log", log_tenure, ["tenure"]),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CATEGORIES)),
    ]).set_output(transform="pandas")
    sampler = RandomOverSampler(random_state=SEED) if oversample else "passthrough"
    return Pipeline([
        ("features", column_transformer), ("sample", sampler), ("model", estimator)
    ])
