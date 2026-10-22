from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def combine_components(
    components,
    weights: Sequence[float] | Mapping[str, float],
    bias: float = 0.0,
    lower_bound: float | None = None,
):
    """Combine generic components without embedding any domain formula."""
    if isinstance(components, Mapping):
        if not isinstance(weights, Mapping):
            raise TypeError("mapping components require mapping weights")
        missing = set(components) - set(weights)
        if missing:
            raise ValueError(f"missing component weights: {sorted(missing)}")
        result = sum(np.asarray(components[k], dtype=float) * float(weights[k]) for k in components)
    else:
        matrix = np.asarray(components, dtype=float)
        vector = np.asarray(list(weights.values()) if isinstance(weights, Mapping) else weights, dtype=float)
        if matrix.shape[-1] != len(vector):
            raise ValueError("component count does not match weight count")
        result = matrix @ vector
    result = np.asarray(result, dtype=float) + float(bias)
    if lower_bound is not None:
        result = np.maximum(result, float(lower_bound))
    return result


class StructuralMultiOutputRegressor:
    def __init__(self, base_estimator, weights, bias: float = 0.0, lower_bound: float | None = None):
        self.base_estimator = base_estimator
        self.weights = weights
        self.bias = bias
        self.lower_bound = lower_bound

    def fit(self, X, components):
        from sklearn.base import clone

        targets = np.asarray(components, dtype=float)
        self.models_ = [clone(self.base_estimator).fit(X, targets[:, i]) for i in range(targets.shape[1])]
        return self

    def predict_components(self, X):
        return np.column_stack([model.predict(X) for model in self.models_])

    def predict(self, X):
        return combine_components(
            self.predict_components(X), self.weights, bias=self.bias, lower_bound=self.lower_bound
        )

