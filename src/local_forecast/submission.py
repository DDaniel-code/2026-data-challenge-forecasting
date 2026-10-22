"""Frozen competition-submission replay with no artifact or model-selection inputs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import feature_options
from .features import TARGET_TIME_COL, build_origin_horizon_frame
from .io import load_panel
from .model_design import numeric_feature_columns, split_model_inputs
from .models.catboost_model import CatBoostPanelRegressor
from .models.extra_trees import ExtraTreesPanelRegressor
from .models.lightgbm_model import LightGBMPanelRegressor
from .ordering import ORIGINAL_ROW_ORDER_COL, canonicalize_panel, restore_original_row_order
from .schema import ForecastSchema
from .validate import validate_panel


HORIZONS = (1, 6, 24, 48)
GENERIC_PREDICTION_COLUMNS = tuple(f"prediction_h{horizon}" for horizon in HORIZONS)
COMPETITION_PREDICTION_COLUMNS = (
    "osi_target_t01h",
    "osi_target_t06h",
    "osi_target_t24h",
    "osi_target_t48h",
)
COMPETITION_KEY_COLUMNS = ("fipsCode", "timestamp_et")
EXPECTED_ROWS = 9_072
EXPECTED_VALID_COUNTS = {1: 9_009, 6: 8_694, 24: 7_560, 48: 6_048}


def load_submission_config(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("submission production config must contain a mapping")
    required = {
        "version",
        "seed",
        "history_length",
        "forecast_length",
        "horizons",
        "runtime",
        "features",
        "models",
        "selected_models",
        "feature_set_map",
        "formulation_map",
        "ensemble_weights",
        "lower_bound",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"submission production config is missing keys: {missing}")
    if int(payload["version"]) != 1:
        raise ValueError("unsupported submission production config version")
    if tuple(int(value) for value in payload["horizons"]) != HORIZONS:
        raise ValueError("submission horizons must be exactly [1, 6, 24, 48]")
    if int(payload["history_length"]) != 72 or int(payload["forecast_length"]) != 144:
        raise ValueError("submission history/forecast lengths are frozen at 72/144")
    selected = list(payload["selected_models"])
    if selected != ["extra_trees", "lightgbm", "catboost"]:
        raise ValueError("submission selected model contract is inconsistent")
    expected_horizons = {f"h{horizon}" for horizon in HORIZONS}
    for field in ("feature_set_map", "formulation_map"):
        decision = payload[field]
        if set(decision) != set(selected):
            raise ValueError(f"{field} must cover exactly the frozen models")
        for model_name in selected:
            if set(decision[model_name]) != expected_horizons:
                raise ValueError(f"{field} is incomplete for {model_name}")
    for model_name, decisions in payload["feature_set_map"].items():
        if set(decisions.values()) - {"basic", "stress"}:
            raise ValueError(f"unsupported feature set in frozen contract for {model_name}")
    for model_name, decisions in payload["formulation_map"].items():
        if set(decisions.values()) - {"S", "H"}:
            raise ValueError(f"unsupported formulation in frozen contract for {model_name}")
    weights = payload["ensemble_weights"]
    if set(weights) != expected_horizons:
        raise ValueError("frozen ensemble weights are incomplete")
    for horizon_key, horizon_weights in weights.items():
        if set(horizon_weights) != set(selected):
            raise ValueError(f"frozen ensemble weights are incomplete for {horizon_key}")
        vector = np.asarray([horizon_weights[name] for name in selected], dtype=float)
        if not np.isfinite(vector).all() or np.any(vector < 0) or not np.isclose(vector.sum(), 1.0):
            raise ValueError(f"frozen ensemble weights are invalid for {horizon_key}")
    if float(payload["lower_bound"]) != 0.0:
        raise ValueError("submission lower bound is frozen at zero")
    return payload


def _make_frozen_model(model_name: str, parameters: Mapping[str, Any]):
    if model_name == "extra_trees":
        return ExtraTreesPanelRegressor(**parameters)
    if model_name == "lightgbm":
        return LightGBMPanelRegressor(**parameters)
    if model_name == "catboost":
        return CatBoostPanelRegressor(**parameters)
    raise ValueError(f"unsupported frozen submission model {model_name!r}")


def _select_frozen_feature_columns(design: pd.DataFrame, schema: ForecastSchema, feature_set: str) -> list[str]:
    all_features = numeric_feature_columns(design, schema)
    if feature_set == "stress":
        return all_features
    if feature_set != "basic":
        raise ValueError(f"unsupported frozen feature set {feature_set!r}")
    return [
        column
        for column in all_features
        if column == "forecast_step"
        or column in {"future__origin_step", "future__target_step"}
        or (column.startswith("future__") and (column.endswith("__current") or column.endswith("__sin") or column.endswith("__cos")))
        or (column.startswith("hist__") and (column.endswith("__last") or column.endswith("__mean")))
    ]


def _expected_prediction_keys(
    metadata: pd.DataFrame,
    *,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
) -> pd.DataFrame:
    expected = metadata.loc[metadata["forecast_step"].isin(HORIZONS)].copy()
    expected = restore_original_row_order(expected, test_panel, schema)
    keys = [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
    if expected.duplicated(keys).any():
        raise ValueError("submission prediction keys are not unique")
    return expected.loc[:, keys]


def _format_generic_submission(
    final_long: pd.DataFrame,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int,
    forecast_length: int,
) -> pd.DataFrame:
    ordered = canonicalize_panel(test_panel, schema)
    origin_pieces: list[pd.DataFrame] = []
    for _, group in ordered.groupby(schema.entity_col, sort=False):
        origins = group.iloc[history_length : history_length + forecast_length][
            [schema.entity_col, schema.time_col, ORIGINAL_ROW_ORDER_COL]
        ].copy()
        origins["_submission_origin_step"] = np.arange(1, forecast_length + 1)
        origin_pieces.append(origins)
    submission = pd.concat(origin_pieces, ignore_index=True).sort_values(
        ORIGINAL_ROW_ORDER_COL, kind="stable"
    )
    keys = [schema.entity_col, schema.time_col]
    for horizon in HORIZONS:
        column = f"prediction_h{horizon}"
        values = final_long.loc[
            final_long["forecast_step"] == horizon, keys + ["prediction"]
        ].rename(columns={"prediction": column})
        submission = submission.merge(values, on=keys, how="left", validate="one_to_one", sort=False)
        valid_mask = submission["_submission_origin_step"] <= forecast_length - horizon
        if not np.isfinite(submission.loc[valid_mask, column]).all():
            raise ValueError(f"missing valid predictions for h{horizon}")
        if submission.loc[~valid_mask, column].notna().any():
            raise ValueError(f"invalid horizon-tail predictions for h{horizon}")
    return (
        submission.sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")
        .drop(columns=[ORIGINAL_ROW_ORDER_COL, "_submission_origin_step"])
        .reset_index(drop=True)
    )


def _validate_final_submission(frame: pd.DataFrame, sample: pd.DataFrame) -> None:
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"submission must contain exactly {EXPECTED_ROWS} rows")
    if list(frame.columns) != list(sample.columns):
        raise ValueError("submission schema does not exactly match sample submission")
    if not frame.loc[:, [column for column in sample.columns if column not in COMPETITION_PREDICTION_COLUMNS]].equals(
        sample.loc[:, [column for column in sample.columns if column not in COMPETITION_PREDICTION_COLUMNS]]
    ):
        raise ValueError("submission identifiers or order differ from sample submission")
    finite_total = 0
    for horizon, column in zip(HORIZONS, COMPETITION_PREDICTION_COLUMNS, strict=True):
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        valid = ~np.isnan(values)
        if int(valid.sum()) != EXPECTED_VALID_COUNTS[horizon]:
            raise ValueError(f"invalid valid-cell count for h{horizon}")
        if not np.isfinite(values[valid]).all() or np.any(values[valid] < 0):
            raise ValueError(f"invalid prediction values for h{horizon}")
        finite_total += int(valid.sum())
    expected_total = sum(EXPECTED_VALID_COUNTS.values())
    if finite_total != expected_total:
        raise ValueError(f"submission must contain exactly {expected_total:,} valid prediction cells")


def reproduce_submission(
    *,
    train_path: str | Path,
    test_path: str | Path,
    sample_submission_path: str | Path,
    output_dir: str | Path,
    schema_path: str | Path,
    production_config_path: str | Path,
) -> Path:
    """Train frozen production models and write one clipped competition submission."""
    schema = ForecastSchema.from_yaml(schema_path)
    frozen = load_submission_config(production_config_path)
    runtime_config = {
        "seed": int(frozen["seed"]),
        "history_length": int(frozen["history_length"]),
        "forecast_length": int(frozen["forecast_length"]),
        "horizons": [int(value) for value in frozen["horizons"]],
        "features": frozen["features"],
        "runtime": frozen["runtime"],
    }
    train = load_panel(train_path)
    test = load_panel(test_path)
    sample_file = Path(sample_submission_path).expanduser().resolve()
    if not sample_file.is_file():
        raise FileNotFoundError("sample submission file not found")
    sample = pd.read_csv(sample_file)
    validate_panel(train, schema, history_length=72, forecast_length=144, require_targets=True)
    validate_panel(test, schema, history_length=72, forecast_length=144, require_targets=False)
    expected_keys: pd.DataFrame | None = None
    prepared: dict[str, dict[str, Any]] = {}

    def inputs(feature_set: str) -> dict[str, Any]:
        if feature_set not in prepared:
            train_design = build_origin_horizon_frame(
                train,
                schema,
                horizons=HORIZONS,
                history_length=72,
                forecast_length=144,
                include_target=True,
                **feature_options(schema, runtime_config, stress=feature_set == "stress"),
            )
            test_design = build_origin_horizon_frame(
                test,
                schema,
                horizons=HORIZONS,
                history_length=72,
                forecast_length=144,
                include_target=False,
                **feature_options(schema, runtime_config, stress=feature_set == "stress"),
            )
            columns = _select_frozen_feature_columns(train_design, schema, feature_set)
            train_inputs = split_model_inputs(train_design, schema, feature_columns=columns, include_target=True)
            test_inputs = split_model_inputs(test_design, schema, feature_columns=columns, include_target=False)
            if list(train_inputs.X.columns) != list(test_inputs.X.columns):
                raise ValueError("training and test feature columns differ")
            prepared[feature_set] = {"train": train_inputs, "test": test_inputs}
        return prepared[feature_set]

    model_predictions: dict[str, pd.DataFrame] = {}
    for model_name in frozen["selected_models"]:
        feature_decisions = frozen["feature_set_map"][model_name]
        formulations = frozen["formulation_map"][model_name]
        sources: dict[str, pd.DataFrame] = {}
        for horizon in HORIZONS:
            horizon_key = f"h{horizon}"
            feature_set = feature_decisions[horizon_key]
            item = inputs(feature_set)
            if expected_keys is None:
                expected_keys = _expected_prediction_keys(item["test"].metadata, test_panel=test, schema=schema)
            if formulations[horizon_key] == "S":
                source_key = f"shared__{feature_set}"
                if source_key not in sources:
                    model = _make_frozen_model(model_name, frozen["models"][model_name]["parameters"])
                    model.fit(item["train"].X, item["train"].y)
                    mask = item["test"].metadata["forecast_step"].isin(
                        [
                            candidate
                            for candidate in HORIZONS
                            if formulations[f"h{candidate}"] == "S"
                            and feature_decisions[f"h{candidate}"] == feature_set
                        ]
                    )
                    source = item["test"].metadata.loc[mask].copy()
                    source["prediction"] = model.predict(item["test"].X.loc[mask])
                    sources[source_key] = restore_original_row_order(source, test, schema)
            else:
                source_key = horizon_key
                if source_key not in sources:
                    model = _make_frozen_model(model_name, frozen["models"][model_name]["parameters"])
                    train_mask = item["train"].metadata["forecast_step"].to_numpy() == horizon
                    test_mask = item["test"].metadata["forecast_step"].to_numpy() == horizon
                    model.fit(item["train"].X.loc[train_mask], item["train"].y.loc[train_mask])
                    source = item["test"].metadata.loc[test_mask].copy()
                    source["prediction"] = model.predict(item["test"].X.loc[test_mask])
                    sources[source_key] = restore_original_row_order(source, test, schema)
        pieces = []
        for horizon in HORIZONS:
            horizon_key = f"h{horizon}"
            source_key = (
                f"shared__{feature_decisions[horizon_key]}"
                if formulations[horizon_key] == "S"
                else horizon_key
            )
            pieces.append(sources[source_key].loc[sources[source_key]["forecast_step"] == horizon])
        composed = pd.concat(pieces, ignore_index=True)
        if expected_keys is None:
            raise AssertionError("frozen model loop produced no prediction keys")
        keys = [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
        composed = expected_keys.merge(composed[keys + ["prediction"]], on=keys, how="left", validate="one_to_one", sort=False)
        if composed["prediction"].isna().any() or not np.isfinite(composed["prediction"]).all():
            raise ValueError(f"incomplete frozen predictions for {model_name}")
        model_predictions[model_name] = composed
    if expected_keys is None:
        raise AssertionError("frozen replay produced no prediction keys")
    final_long = expected_keys.copy()
    final_long["prediction"] = 0.0
    for horizon in HORIZONS:
        mask = final_long["forecast_step"].to_numpy() == horizon
        values = np.column_stack(
            [model_predictions[name].loc[mask, "prediction"].to_numpy(dtype=float) for name in frozen["selected_models"]]
        )
        weights = np.asarray(
            [frozen["ensemble_weights"][f"h{horizon}"][name] for name in frozen["selected_models"]],
            dtype=float,
        )
        final_long.loc[mask, "prediction"] = values @ weights
    generic = _format_generic_submission(final_long, test, schema, history_length=72, forecast_length=144)
    if not set(COMPETITION_KEY_COLUMNS).issubset(generic.columns) or not set(COMPETITION_KEY_COLUMNS).issubset(sample.columns):
        raise ValueError("frozen replay requires the organizer competition submission key schema")
    if not generic.loc[:, COMPETITION_KEY_COLUMNS].equals(sample.loc[:, COMPETITION_KEY_COLUMNS]):
        raise ValueError("test-derived prediction rows do not match sample submission order")
    final = sample.copy()
    for generic_column, submission_column in zip(
        GENERIC_PREDICTION_COLUMNS, COMPETITION_PREDICTION_COLUMNS, strict=True
    ):
        values = generic[generic_column].to_numpy(dtype=float, copy=True)
        valid = ~np.isnan(values)
        values[valid] = np.maximum(values[valid], 0.0)
        final[submission_column] = values
    _validate_final_submission(final, sample)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "final_predictions.csv"
    if output.exists():
        raise FileExistsError("refusing to overwrite final_predictions.csv")
    final.to_csv(output, index=False)
    return output
