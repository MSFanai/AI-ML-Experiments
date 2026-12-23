"""Tune pooled tree regressors and compare them with per-part benchmarks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from .config import SEED
from .evaluate import metrics
from .features import ALPHAS, rolling_origins

GRID = {
    "Historical average": [{}],
    "Naive": [{}],
    "Seasonal naive": [{}],
    "SBA": [{"alpha": a} for a in ALPHAS],
    "Random Forest": [{"min_samples_leaf": n} for n in (3, 12)],
    "Gradient Boosting": [{"max_depth": n} for n in (2, 3)],
}
INPUTS = [
    "lag_1", "lag_2", "lag_4", "lag_52", "average", "mean_4", "mean_13",
    "mean_52", "std_13", "frequency", "sin", "cos",
]


def design(frame: pd.DataFrame) -> pd.DataFrame:
    # Panel membership is fixed and every origin contains the same parts.
    return pd.get_dummies(frame[INPUTS + ["part_id"]], columns=["part_id"], dtype=float)


@dataclass
class Forecaster:
    name: str
    params: dict
    estimator: RandomForestRegressor | GradientBoostingRegressor | None = None

    def fit(self, history: pd.DataFrame):
        if self.name == "Random Forest":
            self.estimator = RandomForestRegressor(
                n_estimators=80, max_features=0.8, random_state=SEED, **self.params
            )
        elif self.name == "Gradient Boosting":
            self.estimator = GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.06, random_state=SEED, **self.params
            )
        elif self.name not in GRID:
            raise ValueError(f"Unknown method: {self.name}")
        if self.estimator is not None:
            self.estimator.fit(design(history), history.demand)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.estimator is not None:
            return self.estimator.predict(design(rows)).clip(min=0)
        columns = {
            "Historical average": "average", "Naive": "lag_1",
            "Seasonal naive": "lag_52", "SBA": f"sba_{self.params.get('alpha')}",
        }
        return rows[columns[self.name]].to_numpy(dtype=float)


def date_range(dates) -> dict:
    return {"start": str(dates[0].date()), "end": str(dates[-1].date()), "weeks": len(dates)}


def backtest(features: pd.DataFrame, splits: dict):
    """Optimize within training, choose a family on validation, then score test."""
    train = features[features.date.isin(splits["train"])]
    validation = features[features.date.isin(splits["validation"])]
    test = features[features.date.isin(splits["test"])]
    folds = list(rolling_origins(splits["train"]))
    report = {
        "splits": {name: date_range(days) for name, days in splits.items()},
        "folds": [{"fit_history": date_range(a), "score": date_range(b)} for a, b in folds],
        "methods": {},
    }
    predictions = {}
    for name, options in GRID.items():
        search = []
        for params in options:
            scores = []
            for fit_dates, score_dates in folds:
                fit = train[train.date.isin(fit_dates)]
                score = train[train.date.isin(score_dates)]
                model = Forecaster(name, params).fit(fit)
                scores.append(metrics(score.demand, model.predict(score))["rmse"])
            search.append({"params": params, "fold_rmse": scores, "mean_rmse": float(np.mean(scores))})
        best = min(search, key=lambda run: run["mean_rmse"])["params"]
        predictions[name] = Forecaster(name, best).fit(train).predict(validation)
        report["methods"][name] = {
            "search": search, "params": best,
            "validation": metrics(validation.demand, predictions[name]),
        }

    methods = report["methods"]
    winner = min(methods, key=lambda name: methods[name]["validation"]["rmse"])
    report["selected"] = winner
    before_test = pd.concat([train, validation])
    scored = test[["date", "part_id", "demand", "lead_weeks"]].copy()
    for name, info in methods.items():
        model = Forecaster(name, info["params"]).fit(before_test)
        scored[name] = model.predict(test)
        info["test"] = metrics(test.demand, scored[name])
    report["test_by_part"] = {
        part: metrics(group.demand, group[winner]) for part, group in scored.groupby("part_id")
    }
    # Freeze uncertainty estimates before the test starts.
    residuals = predictions[winner] - validation.demand
    sigma = residuals.groupby(validation.part_id).std().to_dict()
    deployed = Forecaster(winner, methods[winner]["params"]).fit(features)
    return report, scored, sigma, deployed
