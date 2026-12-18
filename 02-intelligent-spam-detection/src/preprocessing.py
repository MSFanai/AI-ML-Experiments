"""Sparse feature pipelines shared by model selection and inference."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from .data_loader import normalize

# Match words, including numbers, and keep punctuation as individual tokens.
TOKEN_PATTERN = r"\w+|[^\w\s]"
REPRESENTATIONS = ("words", "words+chars")


def features(representation):
    if representation not in REPRESENTATIONS:
        raise ValueError("Unknown text representation.")
    common = {"preprocessor": normalize, "min_df": 2, "sublinear_tf": True}
    words = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), **common)
    branches = [("word", words)]
    if representation == "words+chars":
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common)
        branches.append(("char", chars))
    return Pipeline([("tfidf", FeatureUnion(branches))])
