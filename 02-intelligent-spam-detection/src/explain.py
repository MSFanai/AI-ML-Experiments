"""Show common word associations without exposing rare tokens or contact details."""

import re

import numpy as np
import pandas as pd


def word_weights(pipeline, train):
    classifier = pipeline["classifier"]
    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    elif hasattr(classifier, "feature_log_prob_"):
        weights = np.diff(classifier.feature_log_prob_, axis=0)[0]
    else:
        return pd.DataFrame(columns=["word", "weight", "documents"])
    union = pipeline["features"]["tfidf"]
    words = dict(union.transformer_list)["word"]
    counts = (words.transform(train.message) > 0).sum(axis=0)
    tokens = words.get_feature_names_out()
    frame = pd.DataFrame(
        {
            "word": tokens,
            "weight": weights[: len(tokens)],
            "documents": np.asarray(counts).ravel(),
        }
    )
    visible = frame.word.map(lambda term: bool(re.fullmatch("[a-z]{2,}", term)))
    return frame[visible & (frame.documents >= 20)].sort_values("weight")
