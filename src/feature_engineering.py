"""
feature_engineering.py
----------------------
TF-IDF feature extraction wrapper.

Provides a factory function that returns a fitted TfidfVectorizer and the
transformed train matrix, plus a helper to transform unseen data.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(
    max_features: int = 10_000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create and return an *unfitted* TfidfVectorizer with sensible defaults.

    Parameters
    ----------
    max_features : int
        Maximum number of features (vocabulary size).
    ngram_range : tuple
        Range of n-gram sizes to extract.
    min_df : int
        Ignore terms that appear in fewer than *min_df* documents.
    max_df : float
        Ignore terms that appear in more than *max_df* fraction of documents.
    sublinear_tf : bool
        Apply sublinear TF scaling (1 + log(tf)).

    Returns
    -------
    TfidfVectorizer
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
    )
