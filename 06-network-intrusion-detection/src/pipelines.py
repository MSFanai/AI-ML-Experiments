"""Small, fixed CPU search space. Candidates are evaluated sequentially."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SEED
from .schema import CATEGORICAL, NUMERIC, REDUCED

# Ordered by increasing complexity for exact ties, then by grid position.
GRID = [
    ("Prior", {}),
    ("Logistic", {"C": 1.0, "class_weight": None}),
    ("Logistic", {"C": 1.0, "class_weight": "balanced"}),
    ("Forest", {"min_samples_leaf": 4, "class_weight": "balanced"}),
    ("Forest", {"min_samples_leaf": 1, "class_weight": None}),
    ("Histogram", {"max_leaf_nodes": 15, "class_weight": None}),
    ("Histogram", {"max_leaf_nodes": 31, "class_weight": "balanced"}),
]


def build(candidate, reduced=False):
    family, params = candidate
    numeric = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if family == "Logistic":
        numeric.append(StandardScaler())
    transforms = [("numbers", make_pipeline(*numeric), REDUCED if reduced else NUMERIC)]
    if not reduced:
        # Cap the dense matrix width even on unexpected high-cardinality services.
        categories = make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=32),
        )
        transforms.append(("text", categories, CATEGORICAL))
    if family == "Prior":
        estimator = DummyClassifier(strategy="prior")
    elif family == "Logistic":
        estimator = LogisticRegression(max_iter=1500, random_state=SEED, **params)
    elif family == "Forest":
        estimator = RandomForestClassifier(n_estimators=80, n_jobs=1, random_state=SEED, **params)
    elif family == "Histogram":
        estimator = HistGradientBoostingClassifier(
            max_iter=100, early_stopping=False, random_state=SEED, **params
        )
    else:
        raise ValueError(f"Unknown model: {family}")
    return Pipeline([("features", ColumnTransformer(transforms)), ("model", estimator)])
