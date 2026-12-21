"""Joint routing policy for separately fitted category and intent models."""

import numpy as np

from .config import TASKS


def decisions(models, messages, mapping):
    output = {}
    for task in TASKS:
        model = models[task]
        probabilities = model.predict_proba(messages)
        output[task] = model.classes_[probabilities.argmax(axis=1)]
        output[f"{task}_confidence"] = probabilities.max(axis=1)
    output["consistent"] = np.array([
        mapping[intent] == category
        for category, intent in zip(output["category"], output["intent"])
    ])
    output["confidence"] = np.minimum(output["category_confidence"], output["intent_confidence"])
    return output


def accepted(output, threshold):
    return output["consistent"] & (output["confidence"] >= threshold)


def policy_metrics(output, truth, threshold):
    mask = accepted(output, threshold)
    correct = (output["category"] == truth.category.to_numpy()) & (
        output["intent"] == truth.intent.to_numpy()
    )
    return {
        "threshold": threshold,
        "accepted": int(mask.sum()),
        "coverage": float(mask.mean()),
        "joint_accuracy_accepted": float(correct[mask].mean()) if mask.any() else None,
        "inconsistent": int((~output["consistent"]).sum()),
    }


def select_threshold(output, validation, target=0.995):
    """Maximize coverage subject to a validation joint accuracy target."""
    for percent in range(60, 101):
        stats = policy_metrics(output, validation, percent / 100)
        if (stats["joint_accuracy_accepted"] or 0) >= target:
            return stats
    return policy_metrics(output, validation, 1.01)  # fail closed
