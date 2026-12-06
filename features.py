"""Numeric feature extraction for product titles."""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class TitleStats(BaseEstimator, TransformerMixin):
    """Extract compact, interpretable numeric features from product titles."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X).reshape(-1)
        rows = []
        for value in values:
            title = "" if pd.isna(value) else str(value)
            words = re.findall(r"\b\w+\b", title, flags=re.UNICODE)
            rows.append([
                len(title), len(words), max((len(w) for w in words), default=0),
                sum(ch.isdigit() for ch in title), sum(not ch.isalnum() and not ch.isspace() for ch in title),
                sum(1 for word in title.split() if word.isupper() and len(word) > 1),
                sum(len(word) for word in words) / max(len(words), 1),
            ])
        return np.asarray(rows, dtype=float)
