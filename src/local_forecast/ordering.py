from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ForecastSchema


ORIGINAL_ROW_ORDER_COL = "_original_row_order"
_CANONICAL_TIME_COL = "_canonical_time_value"


def parse_time_values(values: pd.Series, schema: ForecastSchema) -> pd.Series:
    """Parse configured time values without mutating the user-facing time column."""
    if schema.time_is_integer_index:
        parsed = pd.to_numeric(values, errors="coerce")
        invalid = parsed.isna() | ~np.isfinite(parsed.to_numpy(dtype=float))
        if invalid.any():
            raise ValueError("time contains invalid or unparseable values")
        numeric = parsed.to_numpy(dtype=float)
        if not np.allclose(numeric, np.round(numeric)):
            raise ValueError("integer time index contains non-integer values")
        return pd.Series(numeric, index=values.index)
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    if parsed.isna().any():
        raise ValueError("time contains invalid or unparseable values")
    return parsed


def canonicalize_panel(frame: pd.DataFrame, schema: ForecastSchema) -> pd.DataFrame:
    """Validate keys, retain source order internally, and sort by entity then parsed time."""
    missing = sorted({schema.entity_col, schema.time_col} - set(frame.columns))
    if missing:
        raise ValueError(f"missing panel key columns: {missing}")
    if frame.empty:
        raise ValueError("panel is empty")
    if frame[schema.entity_col].isna().any() or frame[schema.time_col].isna().any():
        raise ValueError("entity/time identifiers may not be missing")

    ordered = frame.copy()
    ordered[ORIGINAL_ROW_ORDER_COL] = np.arange(len(ordered), dtype=np.int64)
    ordered[_CANONICAL_TIME_COL] = parse_time_values(ordered[schema.time_col], schema)
    if ordered.duplicated([schema.entity_col, _CANONICAL_TIME_COL]).any():
        raise ValueError("entity/time pairs must be unique")
    ordered = ordered.sort_values(
        [schema.entity_col, _CANONICAL_TIME_COL, ORIGINAL_ROW_ORDER_COL],
        kind="stable",
    )
    return ordered.drop(columns=[_CANONICAL_TIME_COL]).reset_index(drop=True)


def source_is_canonically_sorted(frame: pd.DataFrame, schema: ForecastSchema) -> bool:
    """Return false for valid-but-shuffled input; parsing/key errors are handled by validation."""
    try:
        ordered = canonicalize_panel(frame, schema)
    except (TypeError, ValueError):
        return False
    return np.array_equal(
        ordered[ORIGINAL_ROW_ORDER_COL].to_numpy(),
        np.arange(len(ordered), dtype=np.int64),
    )


def restore_original_row_order(
    rows: pd.DataFrame,
    source_frame: pd.DataFrame,
    schema: ForecastSchema,
) -> pd.DataFrame:
    """Restore source-file order, allowing multiple forecast horizons per source row."""
    source_order = source_frame[[schema.entity_col, schema.time_col]].copy()
    source_order[ORIGINAL_ROW_ORDER_COL] = np.arange(len(source_order), dtype=np.int64)
    restored = rows.merge(
        source_order,
        on=[schema.entity_col, schema.time_col],
        how="left",
        validate="many_to_one",
    )
    if restored[ORIGINAL_ROW_ORDER_COL].isna().any():
        raise ValueError("cannot restore source order because output keys were not found")
    return (
        restored.sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")
        .drop(columns=[ORIGINAL_ROW_ORDER_COL])
        .reset_index(drop=True)
    )
