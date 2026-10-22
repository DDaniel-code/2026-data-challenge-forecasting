from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from ..schema import ForecastSchema
from .trajectory import build_trajectory_frame


TARGET_TIME_COL = "_target_timestamp"
ORIGIN_STEP_FEATURE = "future__origin_step"
TARGET_STEP_FEATURE = "future__target_step"


def valid_rows_per_horizon(forecast_length: int, horizons: Sequence[int]) -> dict[int, int]:
    length = int(forecast_length)
    result = {int(horizon): max(0, length - int(horizon)) for horizon in horizons}
    if any(horizon < 1 or horizon > length for horizon in result):
        raise ValueError("horizons must fall within the forecast window")
    return result


def build_origin_horizon_frame(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    horizons: Sequence[int],
    history_length: int = 72,
    forecast_length: int = 144,
    rolling_windows: Sequence[int] = (3, 6, 12, 24, 48),
    thresholds: Sequence[float] = (),
    interactions: Sequence[Sequence[str]] = (),
    circular_periods: Mapping[str, float] | None = None,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build valid long-form rows keyed by prediction origin and forecast horizon.

    The outage-side history remains fixed to the first ``history_length`` rows. Future covariate
    features and the label are taken at the absolute target timestamp ``origin + horizon``.
    Tail cells whose target timestamp falls outside the configured event window are omitted.
    """
    requested_horizons = tuple(dict.fromkeys(int(value) for value in horizons))
    valid_rows_per_horizon(forecast_length, requested_horizons)
    trajectory = build_trajectory_frame(
        frame,
        schema,
        history_length=history_length,
        forecast_length=forecast_length,
        rolling_windows=rolling_windows,
        thresholds=thresholds,
        interactions=interactions,
        circular_periods=circular_periods,
        include_target=include_target,
    )
    pieces: list[pd.DataFrame] = []
    for _, group in trajectory.groupby(schema.entity_col, sort=False):
        ordered = group.sort_values("forecast_step", kind="stable").reset_index(drop=True)
        if len(ordered) != int(forecast_length):
            raise ValueError("trajectory does not contain the configured forecast window")
        for horizon in requested_horizons:
            valid_count = int(forecast_length) - horizon
            if valid_count <= 0:
                continue
            targets = ordered.iloc[horizon : horizon + valid_count].copy().reset_index(drop=True)
            origins = ordered.iloc[:valid_count].reset_index(drop=True)
            targets[TARGET_TIME_COL] = targets[schema.time_col].to_numpy()
            targets[schema.time_col] = origins[schema.time_col].to_numpy()
            targets["forecast_step"] = horizon
            targets[ORIGIN_STEP_FEATURE] = range(1, valid_count + 1)
            targets[TARGET_STEP_FEATURE] = range(horizon + 1, horizon + valid_count + 1)
            pieces.append(targets)
    if not pieces:
        raise ValueError("origin/horizon task contains no valid target rows")
    result = pd.concat(pieces, ignore_index=True)
    return result.sort_values(
        [schema.entity_col, ORIGIN_STEP_FEATURE, "forecast_step"],
        kind="stable",
    ).reset_index(drop=True)
