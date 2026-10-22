from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..ordering import canonicalize_panel
from ..schema import ForecastSchema
from .future_covariates import build_future_covariate_features
from .history import build_history_features


def build_trajectory_frame(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int = 72,
    forecast_length: int = 144,
    rolling_windows: Sequence[int] = (3, 6, 12, 24, 48),
    thresholds: Sequence[float] = (),
    interactions: Sequence[Sequence[str]] = (),
    circular_periods: Mapping[str, float] | None = None,
    include_target: bool = True,
) -> pd.DataFrame:
    history = build_history_features(frame, schema, history_length=history_length)
    future = build_future_covariate_features(
        frame,
        schema,
        history_length=history_length,
        forecast_length=forecast_length,
        rolling_windows=rolling_windows,
        thresholds=thresholds,
        interactions=interactions,
        circular_periods=circular_periods,
    )
    result = future.merge(history, on=schema.entity_col, how="left", validate="many_to_one")
    if include_target:
        ordered = canonicalize_panel(frame, schema)
        targets = ordered.groupby(schema.entity_col, sort=False).tail(forecast_length)[
            [schema.entity_col, schema.time_col, schema.target_col, *schema.component_cols]
        ]
        result = result.merge(
            targets,
            on=[schema.entity_col, schema.time_col],
            how="left",
            validate="one_to_one",
        )
    return result.sort_values([schema.entity_col, "forecast_step"], kind="stable").reset_index(drop=True)
