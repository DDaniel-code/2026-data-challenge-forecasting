from __future__ import annotations

import numpy as np
import pandas as pd

from ..ordering import canonicalize_panel
from ..schema import ForecastSchema
from .history_lags import derive_history_lag_frame
from .reconstructed_target import RECONSTRUCTED_HISTORY_PREFIX, reconstructed_history_channels


def _slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _recovery_slope(values: np.ndarray) -> float:
    peak = int(np.argmax(values))
    return _slope(values[peak:]) if peak < len(values) - 1 else 0.0


def _summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    diffs = np.diff(values)
    peak = float(np.max(values))
    auc = float(np.sum((values[:-1] + values[1:]) * 0.5)) if len(values) > 1 else 0.0
    return {
        f"{prefix}__last": float(values[-1]),
        f"{prefix}__lag_2": float(values[-2]) if len(values) >= 2 else float(values[-1]),
        f"{prefix}__lag_6": float(values[-6]) if len(values) >= 6 else float(values[0]),
        f"{prefix}__mean": float(np.mean(values)),
        f"{prefix}__std": float(np.std(values)),
        f"{prefix}__min": float(np.min(values)),
        f"{prefix}__max": peak,
        f"{prefix}__q25": float(np.quantile(values, 0.25)),
        f"{prefix}__q50": float(np.quantile(values, 0.50)),
        f"{prefix}__q75": float(np.quantile(values, 0.75)),
        f"{prefix}__slope": _slope(values),
        f"{prefix}__auc": auc,
        f"{prefix}__max_positive_change": float(max(0.0, diffs.max(initial=0.0))),
        f"{prefix}__max_negative_change": float(min(0.0, diffs.min(initial=0.0))),
        f"{prefix}__peak_response": peak,
        f"{prefix}__persistence": float(np.mean(values >= np.quantile(values, 0.75))),
        f"{prefix}__recovery_slope": _recovery_slope(values),
        f"{prefix}__final_peak_ratio": float(values[-1] / peak) if peak != 0 else 0.0,
        f"{prefix}__volatility": float(np.std(diffs)) if len(diffs) else 0.0,
    }


def build_history_features(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int = 72,
) -> pd.DataFrame:
    """Compress exactly the first history_length rows; target is never referenced."""
    rows: list[dict[str, object]] = []
    sorted_frame = canonicalize_panel(frame, schema)
    lag_frame, lag_names = derive_history_lag_frame(
        frame,
        schema,
        history_length=history_length,
    )
    lag_endpoints = (
        lag_frame.groupby(schema.entity_col, sort=False).tail(1).set_index(schema.entity_col)
        if lag_names
        else None
    )
    for entity, group in sorted_frame.groupby(schema.entity_col, sort=False):
        history = group.iloc[:history_length]
        if len(history) != history_length:
            raise ValueError(f"entity {entity!r} has insufficient history")
        row: dict[str, object] = {schema.entity_col: entity}
        for col in schema.observed_history_cols:
            values = history[col].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite historical input in {col!r}")
            row.update(_summary(values, f"hist__{col}"))
        if lag_names and lag_endpoints is not None:
            endpoint = lag_endpoints.loc[entity]
            row.update({name: float(endpoint[name]) for name in lag_names})
        if schema.history_target_reconstruction.enabled:
            reconstructed_channels, reconstructed_names = reconstructed_history_channels(
                history,
                schema,
            )
            reconstructed = reconstructed_channels[:, 0]
            row.update(_summary(reconstructed, RECONSTRUCTED_HISTORY_PREFIX))
            row.update(
                {
                    name: float(reconstructed_channels[-1, index])
                    for index, name in enumerate(reconstructed_names[1:], start=1)
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)
