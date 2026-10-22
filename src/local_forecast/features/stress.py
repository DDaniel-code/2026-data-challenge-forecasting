from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def threshold_features(values: np.ndarray, thresholds: Iterable[float], prefix: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for threshold in thresholds:
        suffix = str(float(threshold)).replace("-", "m").replace(".", "p")
        excess = np.maximum(values - float(threshold), 0.0)
        result[f"{prefix}__exceed_{suffix}"] = float(excess[-1] > 0)
        result[f"{prefix}__duration_{suffix}"] = float(np.sum(excess > 0))
        result[f"{prefix}__stress_{suffix}"] = float(np.sum(np.square(excess)))
    return result

