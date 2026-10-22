from __future__ import annotations

import numpy as np
import pandas as pd

from .ordering import canonicalize_panel, parse_time_values, source_is_canonically_sorted
from .schema import ForecastSchema


def validate_panel(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int = 72,
    forecast_length: int = 144,
    require_targets: bool = True,
) -> dict[str, int | list[str]]:
    required = set(schema.required_columns if require_targets else schema.inference_required_columns)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    ordered = canonicalize_panel(frame, schema)
    counts = ordered.groupby(schema.entity_col, sort=False).size()
    expected = history_length + forecast_length
    if not (counts == expected).all():
        raise ValueError(f"every entity must have exactly {expected} ordered rows")
    for _, group in ordered.groupby(schema.entity_col, sort=False):
        time_values = parse_time_values(group[schema.time_col], schema)
        if not time_values.is_monotonic_increasing:
            raise ValueError("time must increase within each entity")
        if schema.time_is_integer_index:
            values = time_values.to_numpy(dtype=float)
            if not np.allclose(np.diff(values), 1.0):
                raise ValueError("integer time index must advance in unit steps")
    row_number = ordered.groupby(schema.entity_col, sort=False).cumcount()
    known_future = ordered[list(schema.known_future_cols)].to_numpy(dtype=float)
    if not np.isfinite(known_future).all():
        raise ValueError("known-future inputs contain missing or non-finite values")
    history_mask = row_number < history_length
    base_history = ordered.loc[
        history_mask, list(schema.observed_history_cols)
    ].to_numpy(dtype=float)
    if not np.isfinite(base_history).all():
        raise ValueError(
            "observed-history inputs contain missing or non-finite values before the cutoff"
        )
    reconstruction = schema.history_target_reconstruction
    if reconstruction.enabled:
        historical_components = ordered.loc[
            history_mask, list(reconstruction.component_cols)
        ].to_numpy(dtype=float)
        if not np.isfinite(historical_components).all():
            raise ValueError(
                "historical reconstruction components contain missing or non-finite values "
                "before the cutoff"
            )
    if require_targets:
        forecast_mask = (row_number >= history_length) & (row_number < expected)
        forecast_target = ordered.loc[forecast_mask, schema.target_col].to_numpy(dtype=float)
        if not np.isfinite(forecast_target).all():
            raise ValueError("forecast target contains missing or non-finite values")
    return {
        "entities": int(counts.size),
        "rows": int(len(frame)),
        "hours_per_entity": expected,
        "required_base_history_variables": list(schema.observed_history_cols),
        "derived_history_lag_variables": [
            value
            for derivation in schema.history_lag_derivations
            for lag in derivation.lags
            for value in (
                [f"{derivation.source_col}:lag_{lag}", f"{derivation.source_col}:lag_{lag}:missing"]
                if derivation.add_missing_indicators
                else [f"{derivation.source_col}:lag_{lag}"]
            )
        ],
    }


def input_is_temporally_sorted(frame: pd.DataFrame, schema: ForecastSchema) -> bool:
    """Check whether source rows already match deterministic entity/time order."""
    return source_is_canonically_sorted(frame, schema)
