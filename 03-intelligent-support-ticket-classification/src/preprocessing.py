"""Stateless text rules shared by validation, splitting and inference."""

import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import MAX_LENGTH

SLOTS = re.compile(r"\{\{[^{}]*\}\}|\d+")


def normalize(message):
    if not isinstance(message, str) or len(message) > MAX_LENGTH:
        raise ValueError(f"Expected text up to {MAX_LENGTH} characters")
    text = unicodedata.normalize("NFKC", message).casefold().replace("’", "'")
    text = " ".join(SLOTS.sub(" ", text).split())
    if not any(ch.isalpha() for ch in text) or "\x00" in text:
        raise ValueError("Message must contain words and no null bytes")
    return text


def group_key(message):
    """Ignore punctuation and spacing, including within contractions."""
    return "".join(ch for ch in normalize(message) if ch.isalnum())


def vectorizer(features):
    options = {
        "word": dict(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+(?:'\w+)?\b|[!?]"),
        "char": dict(analyzer="char_wb", ngram_range=(3, 5)),
    }
    return TfidfVectorizer(
        preprocessor=normalize, sublinear_tf=True, min_df=2, **options[features]
    )
