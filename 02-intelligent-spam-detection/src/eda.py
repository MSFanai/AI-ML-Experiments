"""Aggregate only training messages. Never publish raw message bodies."""

import re
from collections import Counter

import pandas as pd

from .data_loader import normalize

PATTERNS = {
    "Digit": r"\d",
    "5+ consecutive digits": r"\d{5}",
    "Currency symbol": r"[$£€]",
    "Exclamation mark": r"!",
    "Link prefix": r"(?:https?://|www\.)",
    "Free or win": r"\b(?:free|win)\b",
}


def explore(train):
    lengths = {}
    words = {}
    rates = {}
    for label, group in train.groupby("label"):
        lengths[label] = group.message.str.len()
        texts = group.message.map(normalize)
        counts = Counter(
            word for text in texts for word in re.findall(r"[a-z]{2,}", text)
        )
        words[label] = dict(counts.most_common(10))
        rates[label] = {
            name: float(texts.str.contains(pattern).mean())
            for name, pattern in PATTERNS.items()
        }
    summary = pd.DataFrame(
        {label: sizes.describe() for label, sizes in lengths.items()}
    )
    return summary, words, pd.DataFrame(rates)
