from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression, Ridge


class HurdleRegressor(RegressorMixin, BaseEstimator):
    """Probability above threshold multiplied by conditional magnitude."""

    def __init__(self, threshold: float = 0.0, classifier=None, regressor=None):
        self.threshold = threshold
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        y_array = np.asarray(y, dtype=float)
        positive = y_array > self.threshold
        if positive.all() or (~positive).all():
            self.constant_probability_ = float(positive[0])
            self.classifier_ = None
        else:
            base_classifier = self.classifier if self.classifier is not None else LogisticRegression(max_iter=500)
            self.classifier_ = clone(base_classifier).fit(X, positive.astype(int))
            self.constant_probability_ = None
        base_regressor = self.regressor if self.regressor is not None else Ridge(alpha=1.0)
        self.regressor_ = clone(base_regressor)
        fit_mask = positive if positive.any() else np.ones_like(positive, dtype=bool)
        filtered_X = X.iloc[fit_mask] if hasattr(X, "iloc") else np.asarray(X)[fit_mask]
        self.regressor_.fit(filtered_X, y_array[fit_mask])
        return self

    def predict(self, X):
        if self.classifier_ is None:
            probability = np.full(len(X), self.constant_probability_)
        else:
            probability = self.classifier_.predict_proba(X)[:, 1]
        magnitude = np.maximum(self.regressor_.predict(X), self.threshold)
        return probability * magnitude
