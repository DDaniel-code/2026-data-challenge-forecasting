from __future__ import annotations

import numpy as np
import pandas as pd

from ..ordering import canonicalize_panel
from ..schema import ForecastSchema
from .history_lags import add_grouped_shift_features


RECONSTRUCTED_HISTORY_PREFIX = "derived__hist_target_reconstructed"


def reconstruct_historical_target(history: pd.DataFrame, schema: ForecastSchema) -> np.ndarray:
    """Reconstruct only the supplied history slice; callers must crop at the cutoff first."""
    config = schema.history_target_reconstruction
    if not config.enabled:
        raise ValueError("historical target reconstruction is not enabled")
    ordered = canonicalize_panel(history, schema)
    missing = sorted(set(config.component_cols) - set(ordered.columns))
    if missing:
        raise ValueError(f"missing historical reconstruction components: {missing}")
    components = ordered[list(config.component_cols)].to_numpy(dtype=float)
    if not np.isfinite(components).all():
        raise ValueError("historical reconstruction components contain missing or non-finite values")
    values = components @ np.asarray(config.weights, dtype=float) + float(config.bias)
    if config.lower_bound is not None:
        values = np.maximum(values, float(config.lower_bound))
    return values


def reconstructed_history_channels(
    history: pd.DataFrame,
    schema: ForecastSchema,
) -> tuple[np.ndarray, list[str]]:
    """Return current reconstruction plus safely zero-filled lag channels and missing masks."""
    ordered = canonicalize_panel(history, schema)
    ordered[RECONSTRUCTED_HISTORY_PREFIX] = reconstruct_historical_target(ordered, schema)
    derived, lag_names = add_grouped_shift_features(
        ordered,
        entity_col=schema.entity_col,
        source_col=RECONSTRUCTED_HISTORY_PREFIX,
        lags=schema.history_target_reconstruction.lags,
        prefix=RECONSTRUCTED_HISTORY_PREFIX,
        add_missing_indicators=True,
    )
    names = [RECONSTRUCTED_HISTORY_PREFIX, *lag_names]
    return derived[names].to_numpy(dtype=float), names


def neural_history_feature_count(schema: ForecastSchema) -> int:
    count = len(schema.observed_history_cols)
    count += sum(
        len(derivation.lags) * (2 if derivation.add_missing_indicators else 1)
        for derivation in schema.history_lag_derivations
    )
    if schema.history_target_reconstruction.enabled:
        count += 1 + 2 * len(schema.history_target_reconstruction.lags)
    return count
