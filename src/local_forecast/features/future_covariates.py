from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..ordering import canonicalize_panel
from ..schema import ForecastSchema


def build_future_covariate_features(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int = 72,
    forecast_length: int = 144,
    rolling_windows: Sequence[int] = (3, 6, 12, 24, 48),
    thresholds: Sequence[float] = (),
    interactions: Sequence[Sequence[str]] = (),
    circular_periods: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Build one row per future timestamp using known-future columns only."""
    rows: list[dict[str, object]] = []
    periods = dict(schema.directional_periods if circular_periods is None else circular_periods)
    ordered = canonicalize_panel(frame, schema)
    for entity, group in ordered.groupby(schema.entity_col, sort=False):
        if len(group) < history_length + forecast_length:
            raise ValueError(f"entity {entity!r} has insufficient rows")
        known = group[list(schema.known_future_cols)].iloc[: history_length + forecast_length]
        times = group[schema.time_col].iloc[history_length : history_length + forecast_length]
        for future_index in range(forecast_length):
            absolute = history_length + future_index
            row: dict[str, object] = {
                schema.entity_col: entity,
                schema.time_col: times.iloc[future_index],
                "forecast_step": future_index + 1,
            }
            forecast_slice = known.iloc[history_length : absolute + 1]
            for col in schema.known_future_cols:
                all_values = known[col].to_numpy(dtype=float)
                current = float(all_values[absolute])
                row[f"future__{col}__current"] = current
                for window in rolling_windows:
                    start = max(0, absolute - int(window) + 1)
                    chunk = all_values[start : absolute + 1]
                    row[f"future__{col}__roll{window}_mean"] = float(np.mean(chunk))
                    row[f"future__{col}__roll{window}_max"] = float(np.max(chunk))
                    row[f"future__{col}__roll{window}_min"] = float(np.min(chunk))
                    row[f"future__{col}__roll{window}_sum"] = float(np.sum(chunk))
                exposure = forecast_slice[col].to_numpy(dtype=float)
                row[f"future__{col}__cumulative"] = float(np.sum(exposure))
                row[f"future__{col}__squared_cumulative"] = float(np.sum(np.square(exposure)))
                for threshold in thresholds:
                    key = str(float(threshold)).replace("-", "m").replace(".", "p")
                    excess = np.maximum(exposure - float(threshold), 0)
                    row[f"future__{col}__above_{key}"] = float(current > threshold)
                    row[f"future__{col}__duration_above_{key}"] = float(np.sum(excess > 0))
                    row[f"future__{col}__stress_{key}"] = float(np.sum(np.square(excess)))
                if col in periods:
                    angle = 2 * np.pi * current / float(periods[col])
                    row[f"future__{col}__sin"] = float(np.sin(angle))
                    row[f"future__{col}__cos"] = float(np.cos(angle))
            for pair in interactions:
                if len(pair) != 2 or pair[0] not in schema.known_future_cols or pair[1] not in schema.known_future_cols:
                    raise ValueError(f"invalid interaction pair: {pair}")
                left = float(known[pair[0]].iloc[absolute])
                right = float(known[pair[1]].iloc[absolute])
                row[f"future__interaction__{pair[0]}__{pair[1]}"] = left * right
            rows.append(row)
    return pd.DataFrame(rows)
