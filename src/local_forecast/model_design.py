from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .features.origin_horizon import TARGET_TIME_COL
from .schema import ForecastSchema


MODEL_FEATURE_PREFIXES = ("hist__", "derived__", "future__")


@dataclass
class ModelInputs:
    """Explicit boundary between metadata-bearing work frames and estimator inputs."""

    metadata: pd.DataFrame
    X: pd.DataFrame
    y: pd.Series | None


def is_model_feature_name(column: str) -> bool:
    return column == "forecast_step" or column.startswith(MODEL_FEATURE_PREFIXES)


def validate_model_feature_names(
    feature_columns: Sequence[str],
    *,
    forbidden_columns: Sequence[str] = (),
) -> list[str]:
    features = list(feature_columns)
    invalid = sorted(column for column in features if not is_model_feature_name(column))
    forbidden = sorted(set(features).intersection(forbidden_columns))
    if invalid or forbidden:
        details = []
        if invalid:
            details.append(f"not generated/allowlisted: {invalid}")
        if forbidden:
            details.append(f"forbidden: {forbidden}")
        raise ValueError("invalid final model feature columns; " + "; ".join(details))
    if len(features) != len(set(features)):
        raise ValueError("final model feature columns must be unique")
    if not features:
        raise ValueError("no numeric model features were generated")
    return features


def schema_forbidden_model_columns(schema: ForecastSchema) -> set[str]:
    return {
        schema.entity_col,
        schema.time_col,
        schema.target_col,
        *schema.stratify_cols,
        *schema.component_cols,
        *schema.history_target_reconstruction.component_cols,
        *schema.prohibited_feature_cols,
    }


def numeric_feature_columns(working: pd.DataFrame, schema: ForecastSchema) -> list[str]:
    forbidden = schema_forbidden_model_columns(schema)
    numeric = list(working.select_dtypes(include=[np.number]).columns)
    candidates = [
        column
        for column in numeric
        if column not in forbidden and is_model_feature_name(column)
    ]
    return validate_model_feature_names(candidates, forbidden_columns=forbidden)


def split_model_inputs(
    working: pd.DataFrame,
    schema: ForecastSchema,
    *,
    feature_columns: Sequence[str] | None = None,
    include_target: bool = False,
) -> ModelInputs:
    """Extract metadata and a strictly generated-feature-only estimator matrix."""
    required_metadata = [schema.entity_col, schema.time_col, "forecast_step"]
    missing_metadata = sorted(set(required_metadata) - set(working.columns))
    if missing_metadata:
        raise ValueError(f"working design is missing metadata columns: {missing_metadata}")
    metadata_columns = [
        *required_metadata,
        *([TARGET_TIME_COL] if TARGET_TIME_COL in working.columns else []),
    ]
    forbidden = schema_forbidden_model_columns(schema)
    features = (
        numeric_feature_columns(working, schema)
        if feature_columns is None
        else validate_model_feature_names(feature_columns, forbidden_columns=forbidden)
    )
    missing_features = sorted(set(features) - set(working.columns))
    if missing_features:
        raise ValueError(f"working design is missing model features: {missing_features}")
    X = working.loc[:, features].copy()
    if not all(pd.api.types.is_numeric_dtype(X[column]) for column in X):
        raise ValueError("final model matrix must contain numeric generated features only")
    leaked = sorted(forbidden.intersection(X.columns))
    if leaked:
        raise ValueError(f"forbidden columns reached final model matrix: {leaked}")
    y = None
    if include_target:
        if schema.target_col not in working:
            raise ValueError("training working design is missing the target label")
        y = working[schema.target_col].copy()
    return ModelInputs(
        metadata=working.loc[:, metadata_columns].copy(),
        X=X,
        y=y,
    )
