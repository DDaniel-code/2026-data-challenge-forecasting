from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def rmse(y_true, y_pred) -> float:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape:
        raise ValueError("truth and prediction shapes differ")
    mask = np.isfinite(truth) & np.isfinite(pred)
    if not mask.any():
        raise ValueError("no finite pairs available")
    return float(np.sqrt(np.mean(np.square(truth[mask] - pred[mask]))))


def per_horizon_rmse(y_true, y_pred, horizons: Sequence[int]) -> Mapping[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.ndim != 2 or truth.shape != pred.shape:
        raise ValueError("trajectory arrays must be matching 2D arrays")
    result = {}
    for horizon, index in zip(horizons, np.asarray(horizons, dtype=int) - 1):
        if index < 0 or index >= truth.shape[1]:
            raise ValueError(f"horizon {horizon} outside trajectory")
        result[f"h{horizon}"] = rmse(truth[:, index], pred[:, index])
    return result

