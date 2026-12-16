"""Native importance, permutation tests and additive customer explanations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance

from .config import CATEGORIES, FEATURES, RESULTS, SEED
from .utils import ORANGE, TEAL, plt, save, write_json


def native_importance(finalists: dict) -> pd.DataFrame:
    """Report signed linear weights or native tree scores in their own units."""
    rows = []
    for name, fitted in finalists.items():
        while isinstance(fitted, CalibratedClassifierCV):
            fitted = fitted.calibrated_classifiers_[0].estimator
        model = fitted.named_steps["model"]
        if hasattr(model, "coef_"):
            values, kind = model.coef_[0], "coefficient"
        elif hasattr(model, "feature_importances_"):
            values, kind = model.feature_importances_, "tree_importance"
        else:
            continue
        names = fitted[0].get_feature_names_out()
        for feature, weight in zip(names, values, strict=True):
            rows.append((name, kind, feature, float(weight)))
    return pd.DataFrame(rows, columns=["model", "measure", "feature", "value"])


def shap_values(model, train, sample):
    """Explain transformed columns, then sum contributions by original field."""
    import shap

    background = train.sample(100, random_state=SEED)
    if not isinstance(model, CalibratedClassifierCV) and hasattr(model[-1], "coef_"):
        z = model[0].transform(sample)
        explainer = shap.LinearExplainer(model[-1], model[0].transform(background))
        explanation = explainer(z)
        values = pd.DataFrame(explanation.values, columns=z.columns)
        grouped = pd.DataFrame(index=values.index)
        for col in FEATURES:
            columns = [c for c in values if c.split("__")[1].split("_")[0] == col]
            grouped[col] = values[columns].sum(axis=1)
        return grouped, explanation.base_values, "log-odds"

    # Explain the entire probability function if the winner is nonlinear.
    def encode(frame):
        data = frame.fillna({"TotalCharges": 0}).copy()
        for field, choices in CATEGORIES.items():
            data[field] = pd.Categorical(data[field], categories=choices).codes
        return data.astype(float)

    def score(array):
        frame = pd.DataFrame(array, columns=FEATURES)
        for field, choices in CATEGORIES.items():
            frame[field] = np.array(choices)[frame[field].astype(int)]
        return model.predict_proba(frame)[:, 1]

    explainer = shap.Explainer(score, encode(background.iloc[:32]),
                               algorithm="permutation", seed=SEED)
    explanation = explainer(encode(sample), max_evals=5 * (2 * len(FEATURES) + 1))
    values = pd.DataFrame(explanation.values, columns=FEATURES)
    return values, explanation.base_values, "probability"


def _save_importance(selection, model, test, truth, folder: Path) -> None:
    """Export native weights and repeated raw-column permutation scores."""
    figures = folder / "figures"
    native = native_importance(selection.finalists)
    native.to_csv(folder / "native_importance.csv", index=False)
    selected = native[native.model == selection.winner].set_index("feature")
    if not selected.empty:
        top = selected.value.sort_values(key=abs).tail(12)
        fig, ax = plt.subplots(figsize=(7.8, 6))
        labels = [feature.split("__")[-1] if not feature.startswith("log__")
                  else "log(1 + tenure)" for feature in top.index]
        ax.barh(labels, top, color=[ORANGE if v > 0 else TEAL for v in top])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set(title=f"{selection.winner} • largest absolute weights",
               xlabel=selected.measure.iloc[0].replace("_", " ").capitalize())
        save(fig, figures, "native_importance")
    perm = permutation_importance(model, test, truth, scoring="roc_auc",
                                  n_repeats=10, random_state=SEED, n_jobs=1)
    importance = pd.DataFrame({
        "mean": perm.importances_mean, "std": perm.importances_std,
    }, index=FEATURES).sort_values("mean", ascending=False)
    importance.to_csv(folder / "permutation_importance.csv", index_label="feature")
    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top["mean"], xerr=top["std"], capsize=3, color=TEAL)
    ax.set(title="Permutation importance • holdout",
           xlabel="ROC-AUC decrease ± SD over 10 shuffles")
    save(fig, figures, "importance")


def explain(selection, train, test, truth, folder: Path = RESULTS) -> None:
    """Check SHAP additivity before writing global and individual explanations."""
    model = selection.finalists[selection.winner]
    figures = folder / "figures"
    _save_importance(selection, model, test, truth, folder)
    sample = test.sample(200, random_state=SEED)
    contributions, base, unit = shap_values(model, train, sample)
    scores = contributions.sum(axis=1).to_numpy() + base
    p = model.predict_proba(sample)[:, 1]
    reconstructed = expit(scores) if unit == "log-odds" else scores
    np.testing.assert_allclose(reconstructed, p, atol=1e-6)
    global_shap = contributions.abs().mean().sort_values(ascending=False)
    global_shap.to_csv(folder / "shap_summary.csv", index_label="feature",
                       header=["mean_absolute_shap"])
    fig, ax = plt.subplots(figsize=(8, 5))
    top = global_shap.head(12).iloc[::-1]
    ax.barh(top.index, top.values, color=TEAL)
    ax.set(title=f"Global SHAP • {len(sample)} holdout customers",
           xlabel=f"Mean absolute contribution ({unit})")
    save(fig, figures, "shap_summary")

    _save_examples(contributions, base, unit, p, sample, folder)


def _save_examples(contributions, base, unit, p, sample, folder: Path) -> None:
    """Compare the two extremes of the sample on the same horizontal scale."""
    examples = {}
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 8.8), sharex=True)
    for ax, name, index in zip(axes, ["Higher", "Lower"], [p.argmax(), p.argmin()]):
        row = contributions.iloc[index].sort_values(key=abs, ascending=False)
        examples[name] = {
            "baseline": float(base[index]), "probability": float(p[index]),
            "contributions": row.to_dict(),
        }
        shown = row.head(7).iloc[::-1]
        labels = []
        for col in shown.index:
            value = sample.iloc[index][col]
            if pd.isna(value):
                value = "0 (imputed)"
            labels.append(f"{col} = {value}")
        ax.barh(labels, shown, color=[ORANGE if value > 0 else TEAL for value in shown])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set(title=f"{name} risk • {p[index]:.1%}", xlabel=f"Contribution ({unit})")
    fig.suptitle("Individual SHAP • seven largest contributions", weight="bold")
    axes[0].tick_params(labelbottom=True)
    save(fig, folder / "figures", "shap_individual")
    write_json(folder / "shap_examples.json", {"unit": unit, "examples": examples})
