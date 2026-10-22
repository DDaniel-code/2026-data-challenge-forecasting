from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class ConstantRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, value: float = 0.0):
        self.value = value

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.full(len(X), float(self.value))


class LastValueRegressor(RegressorMixin, BaseEstimator):
    """Return a named historical last-value column from a DataFrame."""

    def __init__(self, feature_name: str):
        self.feature_name = feature_name

    def fit(self, X, y):
        if not hasattr(X, "columns") or self.feature_name not in X.columns:
            raise ValueError(f"missing persistence feature {self.feature_name!r}")
        return self

    def predict(self, X):
        return np.asarray(X[self.feature_name], dtype=float)

