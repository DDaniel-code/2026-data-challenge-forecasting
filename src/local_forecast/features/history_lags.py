from __future__ import annotations

import numpy as np
import pandas as pd

from ..ordering import canonicalize_panel
from ..schema import ForecastSchema


HISTORY_LAG_PREFIX = "derived__hist_lag"


def history_lag_prefix(source_col: str) -> str:
    return f"{HISTORY_LAG_PREFIX}__{source_col}"


def add_grouped_shift_features(
    history: pd.DataFrame,
    *,
    entity_col: str,
    source_col: str,
    lags,
    prefix: str,
    add_missing_indicators: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Derive entity-scoped shifts; startup gaps are zeroed only after masks are recorded."""
    result = history.copy()
    source = pd.to_numeric(result[source_col], errors="coerce")
    if not np.isfinite(source.to_numpy(dtype=float)).all():
        raise ValueError(f"non-finite base historical input in {source_col!r}")
    result[source_col] = source
    names: list[str] = []
    grouped = result.groupby(entity_col, sort=False)[source_col]
    for lag in lags:
        name = f"{prefix}__lag_{int(lag)}"
        shifted = grouped.shift(int(lag))
        missing = shifted.isna()
        result[name] = shifted.mask(missing, 0.0).astype(float)
        names.append(name)
        if add_missing_indicators:
            missing_name = f"{name}__missing"
            result[missing_name] = missing.astype(float)
            names.append(missing_name)
    return result, names


def derive_history_lag_frame(
    frame: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int = 72,
) -> tuple[pd.DataFrame, list[str]]:
    """Create configured lags from canonical, history-only rows."""
    ordered = canonicalize_panel(frame, schema)
    history = ordered.groupby(schema.entity_col, sort=False).head(history_length).copy()
    keep = [schema.entity_col, schema.time_col]
    derived_names: list[str] = []
    for derivation in schema.history_lag_derivations:
        history, names = add_grouped_shift_features(
            history,
            entity_col=schema.entity_col,
            source_col=derivation.source_col,
            lags=derivation.lags,
            prefix=history_lag_prefix(derivation.source_col),
            add_missing_indicators=derivation.add_missing_indicators,
        )
        derived_names.extend(names)
    return history[[*keep, *derived_names]], derived_names


def history_lag_channels(
    history: pd.DataFrame,
    schema: ForecastSchema,
) -> tuple[np.ndarray, list[str]]:
    derived, names = derive_history_lag_frame(
        history,
        schema,
        history_length=len(history),
    )
    return derived[names].to_numpy(dtype=float), names
