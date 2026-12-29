"""Prespecified experiment settings, relative to the experiment directory."""
from pathlib import Path

SEED = 42
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
RAW = Path("data/raw/creditcard.csv")
MODEL = Path("models/review.joblib")
RESULTS = Path("results")
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
COLUMNS = ["Time", *FEATURES, "Class"]
COUNTS = {0: 284315, 1: 492}
BOUNDARIES = (0.6, 0.8)
BLOCKS = 4
BUDGET = 5
BUDGETS = (1, BUDGET, 10)
SCALE = 10_000
BANDS = (0, 10, 50, 100, 500, 1000)
REPEATS = 5
IMPORTANCE_ROWS = 15_000

# Insertion order is the final tie breaker.
GRID = {
    "Prior": ("dummy", {"strategy": "prior"}),
    "Logit": ("logit", {"C": 0.1}),
    "Logit weighted": ("logit", {"C": 1.0, "class_weight": "balanced"}),
    "Forest shallow": ("forest", {"max_depth": 10, "min_samples_leaf": 4}),
    "Forest weighted": ("forest", {"max_depth": 18, "min_samples_leaf": 2,
                                   "class_weight": "balanced_subsample"}),
    "Forest deep": ("forest", {"max_depth": None, "min_samples_leaf": 1}),
    "Boost small": ("boost", {"max_leaf_nodes": 7, "l2_regularization": 2.0}),
    "Boost weighted": ("boost", {"max_leaf_nodes": 15, "l2_regularization": 5.0,
                                 "class_weight": "balanced"}),
}
