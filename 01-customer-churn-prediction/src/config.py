"""Paths and fixed data contract for training and prediction."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "churn.joblib"
SEED = 42
FOLDS = 5
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
CATEGORIES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{name: ["Yes", "No", "No internet service"] for name in ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}
FEATURES = [*NUMERIC, *CATEGORIES]
SCHEMA = {"features": FEATURES, "categories": CATEGORIES, "numeric": NUMERIC}
