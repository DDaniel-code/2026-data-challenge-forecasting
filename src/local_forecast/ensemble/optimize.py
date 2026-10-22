from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def optimize_simplex_weights(predictions, y_true) -> np.ndarray:
    matrix = np.asarray(predictions, dtype=float)
    truth = np.asarray(y_true, dtype=float)
    if matrix.ndim != 2 or truth.shape != (matrix.shape[0],):
        raise ValueError("predictions must be rows x models and truth must be one-dimensional")
    if not np.isfinite(matrix).all() or not np.isfinite(truth).all():
        raise ValueError("blend inputs must be finite")
    n_models = matrix.shape[1]
    if n_models < 1:
        raise ValueError("at least one model is required")

    def objective(weights):
        return float(np.mean(np.square(truth - matrix @ weights)))

    result = minimize(
        objective,
        np.full(n_models, 1.0 / n_models),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"simplex optimization failed: {result.message}")
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()

