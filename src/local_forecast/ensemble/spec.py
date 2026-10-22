from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .optimize import optimize_simplex_weights


def optimize_horizon_weights(
    oof: pd.DataFrame,
    *,
    model_prediction_columns: Mapping[str, str],
    horizons: Sequence[int],
    target_col: str = "target",
) -> dict[str, dict[str, float]]:
    models = list(model_prediction_columns)
    columns = [model_prediction_columns[model] for model in models]
    weights: dict[str, dict[str, float]] = {}
    for horizon in horizons:
        subset = oof.loc[oof["forecast_step"] == int(horizon)]
        if subset.empty:
            raise ValueError(f"missing OOF rows for horizon {int(horizon)}")
        vector = optimize_simplex_weights(
            subset.loc[:, columns].to_numpy(),
            subset[target_col].to_numpy(),
        )
        weights[f"h{int(horizon)}"] = {
            model: float(weight) for model, weight in zip(models, vector, strict=True)
        }
    return weights


def validate_ensemble_spec(
    specification: dict,
    *,
    selected_models: Sequence[str] | None = None,
    horizons: Sequence[int] | None = None,
) -> dict[str, dict[str, float]]:
    if specification.get("status") != "complete":
        raise ValueError("ensemble specification is not complete")
    models = specification.get("models")
    if not isinstance(models, list) or not models or len(models) != len(set(models)):
        raise ValueError("ensemble specification requires unique model names")
    if selected_models is not None and models != list(selected_models):
        raise ValueError("locked selected models do not match ensemble model names")
    configured_horizons = specification.get("horizons")
    if not isinstance(configured_horizons, list):
        raise ValueError("ensemble specification is missing horizons")
    normalized_horizons = [int(value) for value in configured_horizons]
    if horizons is not None and normalized_horizons != [int(value) for value in horizons]:
        raise ValueError("locked OOF and ensemble horizons do not match")
    raw_weights = specification.get("weights")
    if not isinstance(raw_weights, dict):
        raise ValueError("ensemble specification is missing production weights")
    expected_horizon_keys = {f"h{horizon}" for horizon in normalized_horizons}
    if set(raw_weights) != expected_horizon_keys:
        raise ValueError("ensemble production weights do not cover the locked horizons exactly")
    normalized: dict[str, dict[str, float]] = {}
    for horizon_key in [f"h{horizon}" for horizon in normalized_horizons]:
        model_weights = raw_weights[horizon_key]
        if not isinstance(model_weights, dict) or set(model_weights) != set(models):
            raise ValueError(f"ensemble weights for {horizon_key} do not match locked models")
        values = np.asarray([model_weights[model] for model in models], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"ensemble weights for {horizon_key} must be finite")
        if (values < 0).any():
            raise ValueError(f"ensemble weights for {horizon_key} must be nonnegative")
        if not np.isclose(values.sum(), 1.0, atol=1e-8):
            raise ValueError(f"ensemble weights for {horizon_key} must sum to one")
        normalized[horizon_key] = {
            model: float(value) for model, value in zip(models, values, strict=True)
        }
    return normalized


def load_ensemble_spec(path: str | Path) -> dict:
    source = Path(path)
    if not source.is_file():
        raise ValueError("ensemble_spec.json was not found")
    specification = json.loads(source.read_text(encoding="utf-8"))
    validate_ensemble_spec(specification)
    return specification
