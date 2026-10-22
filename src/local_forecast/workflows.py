from __future__ import annotations

from typing import Any

import pandas as pd

from .config import feature_options
from .features import build_origin_horizon_frame, build_trajectory_frame
from .model_design import numeric_feature_columns, split_model_inputs
from .models.factory import make_model
from .ordering import restore_original_row_order
from .schema import ForecastSchema
from .validate import validate_panel


def build_design(
    panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    *,
    include_target: bool,
    stress: bool = True,
) -> pd.DataFrame:
    return build_trajectory_frame(
        panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        include_target=include_target,
        **feature_options(schema, config, stress=stress),
    )


def build_scoring_design(
    panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    *,
    include_target: bool,
    stress: bool = True,
) -> pd.DataFrame:
    """Build the official rolling-origin, four-horizon long-form task design."""
    return build_origin_horizon_frame(
        panel,
        schema,
        horizons=config["horizons"],
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        include_target=include_target,
        **feature_options(schema, config, stress=stress),
    )


def fit_model_bundle(
    train_panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    *,
    model_name: str,
    smoke: bool = False,
    stress: bool = True,
) -> dict[str, Any]:
    validate_panel(
        train_panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        require_targets=True,
    )
    design = build_design(train_panel, schema, config, include_target=True, stress=stress)
    model_inputs = split_model_inputs(design, schema, include_target=True)
    features = list(model_inputs.X.columns)
    persistence_feature = f"hist__{schema.observed_history_cols[0]}__last"
    model = make_model(
        model_name,
        seed=int(config["seed"]),
        threads=int(config["runtime"].get("cpu_threads", 4)),
        smoke=smoke,
        persistence_feature=persistence_feature,
    )
    model.fit(model_inputs.X, model_inputs.y)
    return {
        "model": model,
        "model_name": model_name,
        "features": features,
        "schema": schema,
        "config": config,
        "stress": stress,
    }


def predict_model_bundle(test_panel: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    schema: ForecastSchema = bundle["schema"]
    config = bundle["config"]
    validate_panel(
        test_panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        require_targets=False,
    )
    design = build_design(
        test_panel,
        schema,
        config,
        include_target=False,
        stress=bool(bundle.get("stress", True)),
    )
    model_inputs = split_model_inputs(
        design,
        schema,
        feature_columns=bundle["features"],
        include_target=False,
    )
    result = model_inputs.metadata.copy()
    result["prediction"] = bundle["model"].predict(model_inputs.X)
    return restore_original_row_order(result, test_panel, schema)
