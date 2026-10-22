from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..indexing import assert_entity_disjoint
from ..model_design import is_model_feature_name, validate_model_feature_names


def _default_features(frame: pd.DataFrame, excluded: set[str]) -> list[str]:
    cols = [
        col
        for col in frame.select_dtypes(include=[np.number]).columns
        if col not in excluded
        and is_model_feature_name(col)
    ]
    if not cols:
        raise ValueError("no numeric model features found")
    return cols


def run_oof(
    frame: pd.DataFrame,
    folds: pd.DataFrame,
    estimator,
    *,
    entity_col: str,
    target_col: str,
    feature_cols: Sequence[str] | None = None,
    prediction_col: str = "prediction",
    model_dir: str | Path | None = None,
    metadata_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Entity-disjoint pooled OOF for a shared trajectory regressor."""
    fold_map = folds.set_index(entity_col)["fold"]
    row_folds = frame[entity_col].map(fold_map)
    if row_folds.isna().any():
        raise ValueError("some rows have no fold assignment")
    requested_features = (
        _default_features(frame, {target_col, "fold"})
        if feature_cols is None
        else list(feature_cols)
    )
    features = validate_model_feature_names(
        requested_features,
        forbidden_columns=(entity_col, target_col, "fold"),
    )
    predictions = np.full(len(frame), np.nan)
    assigned_fold = np.full(len(frame), -1, dtype=int)
    for fold in sorted(folds["fold"].unique()):
        valid_mask = row_folds.to_numpy() == fold
        train_mask = ~valid_mask
        train_entities = frame.loc[train_mask, entity_col].unique()
        valid_entities = frame.loc[valid_mask, entity_col].unique()
        assert_entity_disjoint(train_entities, valid_entities)
        model = clone(estimator)
        model.fit(frame.loc[train_mask, features], frame.loc[train_mask, target_col])
        predictions[valid_mask] = model.predict(frame.loc[valid_mask, features])
        assigned_fold[valid_mask] = int(fold)
        if model_dir is not None:
            import joblib

            destination = Path(model_dir)
            destination.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, destination / f"fold_{int(fold)}.joblib")
    if not np.isfinite(predictions).all() or (assigned_fold < 0).any():
        raise AssertionError("OOF coverage is incomplete or non-finite")
    result_cols = [entity_col]
    for candidate in metadata_cols:
        if candidate in frame.columns and candidate not in result_cols:
            result_cols.append(candidate)
    for candidate in ("forecast_step", target_col):
        if candidate in frame.columns and candidate not in result_cols:
            result_cols.append(candidate)
    result = frame[result_cols].copy()
    result["fold"] = assigned_fold
    result[prediction_col] = predictions
    return result


def run_horizon_specific_oof(
    frame: pd.DataFrame,
    folds: pd.DataFrame,
    estimator_factory: Callable[[int], object],
    *,
    horizons: Sequence[int],
    entity_col: str,
    target_col: str,
    feature_cols: Sequence[str] | None = None,
    model_dir: str | Path | None = None,
    metadata_cols: Sequence[str] = (),
) -> pd.DataFrame:
    if "forecast_step" not in frame:
        raise ValueError("frame requires forecast_step")
    pieces = []
    for horizon in horizons:
        subset = frame.loc[frame["forecast_step"] == int(horizon)].copy()
        if subset.empty:
            raise ValueError(f"no rows for horizon {horizon}")
        piece = run_oof(
            subset,
            folds,
            estimator_factory(int(horizon)),
            entity_col=entity_col,
            target_col=target_col,
            feature_cols=feature_cols,
            model_dir=(Path(model_dir) / f"h{int(horizon)}") if model_dir is not None else None,
            metadata_cols=metadata_cols,
        )
        pieces.append(piece)
    sort_columns = [entity_col, *[col for col in metadata_cols if col in pieces[0]], "forecast_step"]
    return pd.concat(pieces, ignore_index=True).sort_values(sort_columns, kind="stable").reset_index(
        drop=True
    )
