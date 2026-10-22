from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .ensemble import load_ensemble_spec, validate_ensemble_spec
from .features import TARGET_TIME_COL, valid_rows_per_horizon
from .locking import (
    canonical_json_sha256,
    file_sha256,
    model_parameter_manifest,
    model_parameter_sha256,
)
from .locked_decisions import (
    normalize_feature_hashes,
    normalize_feature_set_map,
    normalize_formulation_map,
    normalize_source_map,
)
from .model_design import split_model_inputs
from .models.factory import make_model
from .ordering import ORIGINAL_ROW_ORDER_COL, canonicalize_panel, restore_original_row_order
from .pipeline import FINAL_OOF_HORIZONS, select_feature_columns
from .schema import ForecastSchema
from .validate import validate_panel
from .workflows import build_scoring_design


def _read_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise ValueError(f"required {label} artifact was not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_locked_production_contract(
    schema: ForecastSchema,
    config: dict,
    final_oof_dir: str | Path,
    ensemble_dir: str | Path,
) -> dict[str, Any]:
    oof_dir = Path(final_oof_dir)
    ensemble_path = Path(ensemble_dir)
    status_path = oof_dir / "status.json"
    status = _read_json(status_path, "final OOF status")
    if (
        status.get("status") != "complete"
        or status.get("mode") != "final_oof"
        or status.get("folds") != 5
    ):
        raise ValueError("final OOF evidence is not a completed locked 5-fold run")

    selected_models = status.get("selected_models")
    feature_set_map = status.get("feature_set_map")
    formulation_map = status.get("formulation_map")
    horizons = status.get("horizons", config.get("horizons"))
    if not isinstance(selected_models, list) or not selected_models:
        raise ValueError("locked final OOF is missing selected_models")
    if horizons != list(FINAL_OOF_HORIZONS):
        raise ValueError("locked final OOF horizons are missing or unsupported")
    normalized_feature_sets = normalize_feature_set_map(
        feature_set_map,
        selected_models=selected_models,
        horizons=horizons,
    )
    normalized_formulations = normalize_formulation_map(
        formulation_map,
        selected_models=selected_models,
        horizons=horizons,
    )
    normalized_source_map = normalize_source_map(
        status.get("source_map"),
        selected_models=selected_models,
        horizons=horizons,
        feature_set_map=normalized_feature_sets,
        formulation_map=normalized_formulations,
    )
    per_entity_counts = valid_rows_per_horizon(int(config["forecast_length"]), horizons)
    task_layout = {
        "origins_per_entity": int(config["forecast_length"]),
        "valid_rows_per_horizon": {
            f"h{horizon}": count for horizon, count in per_entity_counts.items()
        },
        "tail_policy": "drop_invalid_targets",
    }
    if status.get("task_layout") not in (None, task_layout):
        raise ValueError("locked final OOF task layout is inconsistent")
    config_sha256 = canonical_json_sha256(config)
    schema_sha256 = canonical_json_sha256(schema.to_dict())
    if status.get("config_sha256") not in (None, config_sha256):
        raise ValueError("runtime config does not match locked final OOF config")
    if status.get("schema_sha256") not in (None, schema_sha256):
        raise ValueError("runtime schema does not match locked final OOF schema")
    resolved_config = _read_json(oof_dir / "resolved_config.json", "resolved config")
    schema_snapshot = _read_json(oof_dir / "schema_snapshot.json", "schema snapshot")
    if canonical_json_sha256(resolved_config) != config_sha256:
        raise ValueError("locked resolved config is inconsistent")
    if canonical_json_sha256(schema_snapshot) != schema_sha256:
        raise ValueError("locked schema snapshot is inconsistent")
    fold_lock = _read_json(oof_dir / "fold_lock.json", "fold lock")
    fold_sha256 = fold_lock.get("sha256")
    if not fold_sha256 or status.get("fold_sha256") not in (None, fold_sha256):
        raise ValueError("locked fold metadata is inconsistent")
    seed = int(fold_lock.get("seed"))
    if seed != int(config["seed"]) or status.get("seed") not in (None, seed):
        raise ValueError("runtime seed does not match locked final OOF seed")

    model_metadata: dict[str, dict] = {}
    for model_name in selected_models:
        metadata = _read_json(
            oof_dir / "sources" / model_name / "metadata.json",
            "model source metadata",
        )
        if metadata.get("model") != model_name:
            raise ValueError("locked model source identity is inconsistent")
        if "feature_set_map" in metadata:
            if metadata.get("feature_set_map") != normalized_feature_sets[model_name]:
                raise ValueError("locked model feature-set metadata is inconsistent")
        elif any(
            value != metadata.get("feature_set")
            for value in normalized_feature_sets[model_name].values()
        ):
            raise ValueError("locked model feature-set metadata is inconsistent")
        if metadata.get("formulation_map") != normalized_formulations[model_name]:
            raise ValueError("locked model formulation metadata is inconsistent")
        if "source_map" in metadata:
            if metadata.get("source_map") != normalized_source_map[model_name]:
                raise ValueError("locked model source-map metadata is inconsistent")
        if metadata.get("config_sha256") not in (None, config_sha256):
            raise ValueError("locked model config provenance is inconsistent")
        if metadata.get("schema_sha256") not in (None, schema_sha256):
            raise ValueError("locked model schema provenance is inconsistent")
        if metadata.get("task_layout") not in (None, task_layout):
            raise ValueError("locked model task-layout provenance is inconsistent")
        if metadata.get("fold_sha256") != fold_sha256:
            raise ValueError("locked model fold provenance is inconsistent")
        feature_hashes = normalize_feature_hashes(
            metadata.get("feature_sha256"), horizons=horizons
        )
        model_metadata[model_name] = {
            **metadata,
            "feature_sha256_by_horizon": feature_hashes,
        }

    ensemble_status = _read_json(ensemble_path / "status.json", "ensemble status")
    ensemble_spec_path = ensemble_path / "ensemble_spec.json"
    if (
        ensemble_status.get("status") != "complete"
        or ensemble_status.get("mode") != "locked_oof_ensemble"
        or ensemble_status.get("ensemble_spec_sha256") != file_sha256(ensemble_spec_path)
    ):
        raise ValueError("ensemble evidence is not a completed locked specification")
    ensemble_spec = load_ensemble_spec(ensemble_spec_path)
    weights = validate_ensemble_spec(
        ensemble_spec,
        selected_models=selected_models,
        horizons=horizons,
    )
    effective_contract = {
        "feature_set_map": feature_set_map,
        "formulation_map": formulation_map,
        "seed": seed,
        "config_sha256": config_sha256,
        "schema_sha256": schema_sha256,
        "fold_sha256": fold_sha256,
        "task_layout": task_layout,
    }
    if status.get("source_map") is not None:
        effective_contract["source_map"] = normalized_source_map
    for field, expected_value in effective_contract.items():
        if ensemble_spec.get(field) != expected_value:
            raise ValueError(f"locked OOF and ensemble {field} do not match")
    if ensemble_spec.get("locked_status_sha256") != file_sha256(status_path):
        raise ValueError("ensemble specification does not match locked OOF status")
    for model_name in selected_models:
        oof_path = oof_dir / f"FINAL_{model_name}_oof.csv"
        if ensemble_spec.get("locked_oof_sha256", {}).get(model_name) != file_sha256(oof_path):
            raise ValueError("ensemble specification does not match locked model OOF")
        if ensemble_spec.get("feature_sha256", {}).get(model_name) != model_metadata[model_name].get(
            "feature_sha256"
        ):
            raise ValueError("ensemble feature provenance is inconsistent")
        parameter_sha256 = ensemble_spec.get("model_parameter_sha256", {}).get(model_name)
        if not parameter_sha256:
            raise ValueError("ensemble model-parameter provenance is incomplete")
        if model_metadata[model_name].get("model_parameter_sha256") not in (
            None,
            parameter_sha256,
        ):
            raise ValueError("ensemble model-parameter provenance is inconsistent")
        model_metadata[model_name] = {
            **model_metadata[model_name],
            "config_sha256": config_sha256,
            "schema_sha256": schema_sha256,
            "model_parameter_sha256": parameter_sha256,
        }

    normalized_status = {
        **status,
        "horizons": horizons,
        "seed": seed,
        "config_sha256": config_sha256,
        "schema_sha256": schema_sha256,
        "fold_sha256": fold_sha256,
        "task_layout": task_layout,
    }

    return {
        "selected_models": selected_models,
        "feature_set_map": feature_set_map,
        "feature_set_by_horizon": normalized_feature_sets,
        "formulation_map": formulation_map,
        "formulation_by_horizon": normalized_formulations,
        "source_map": normalized_source_map,
        "horizons": horizons,
        "weights": weights,
        "status": normalized_status,
        "model_metadata": model_metadata,
        "ensemble_spec": ensemble_spec,
        "ensemble_spec_sha256": file_sha256(ensemble_spec_path),
    }


def _source_prediction_frame(
    metadata: pd.DataFrame,
    prediction: np.ndarray,
    *,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
    source_type: str,
) -> pd.DataFrame:
    result = metadata.copy()
    result["prediction"] = np.asarray(prediction, dtype=float)
    result["source_type"] = source_type
    if not np.isfinite(result["prediction"]).all():
        raise ValueError("source predictions must be finite")
    return restore_original_row_order(result, test_panel, schema)


def _expected_prediction_keys(
    metadata: pd.DataFrame,
    *,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
    horizons: Sequence[int],
) -> pd.DataFrame:
    expected = metadata.loc[metadata["forecast_step"].isin(horizons)].copy()
    expected = restore_original_row_order(expected, test_panel, schema)
    if expected.duplicated([schema.entity_col, schema.time_col, "forecast_step"]).any():
        raise ValueError("expected prediction keys are not unique")
    return expected


def compose_model_predictions(
    source_predictions: Mapping[str, pd.DataFrame],
    formulation_map: Mapping[str, str],
    expected_keys: pd.DataFrame,
    *,
    schema: ForecastSchema,
    source_key_map: Mapping[str, str] | None = None,
    feature_set_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for horizon in FINAL_OOF_HORIZONS:
        horizon_key = f"h{horizon}"
        formulation = formulation_map[horizon_key]
        source_key = (
            source_key_map[horizon_key]
            if source_key_map is not None
            else ("shared" if formulation == "S" else horizon_key)
        )
        source = source_predictions.get(source_key)
        if source is None:
            raise ValueError(f"missing required source predictions for {horizon_key}")
        piece = source.loc[source["forecast_step"] == horizon].copy()
        piece["formulation"] = formulation
        if feature_set_map is not None:
            piece["feature_set"] = feature_set_map[horizon_key]
        pieces.append(piece)
    combined = pd.concat(pieces, ignore_index=True)
    keys = [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
    if combined.duplicated(keys).any():
        raise ValueError("composed model predictions contain duplicate keys")
    expected = expected_keys.loc[:, keys].copy()
    provenance_columns = ["prediction", "formulation", "source_type"]
    if feature_set_map is not None:
        provenance_columns.append("feature_set")
    composed = expected.merge(
        combined[keys + provenance_columns],
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if composed["prediction"].isna().any():
        raise ValueError("composed model horizon prediction coverage is incomplete")
    requested = composed["forecast_step"].map(
        {horizon: formulation_map[f"h{horizon}"] for horizon in FINAL_OOF_HORIZONS}
    )
    if not composed["formulation"].equals(requested):
        raise ValueError("composed model prediction provenance is inconsistent")
    if feature_set_map is not None:
        requested_features = composed["forecast_step"].map(
            {
                horizon: feature_set_map[f"h{horizon}"]
                for horizon in FINAL_OOF_HORIZONS
            }
        )
        if not composed["feature_set"].equals(requested_features):
            raise ValueError("composed model feature-set provenance is inconsistent")
    if not np.isfinite(composed["prediction"]).all():
        raise ValueError("composed model predictions must be finite")
    return composed


def apply_locked_ensemble(
    model_predictions: Mapping[str, pd.DataFrame],
    weights: Mapping[str, Mapping[str, float]],
    expected_keys: pd.DataFrame,
    *,
    schema: ForecastSchema,
) -> pd.DataFrame:
    models = list(model_predictions)
    validate_ensemble_spec(
        {
            "status": "complete",
            "models": models,
            "horizons": list(FINAL_OOF_HORIZONS),
            "weights": weights,
        },
        selected_models=models,
        horizons=FINAL_OOF_HORIZONS,
    )
    keys = [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
    combined = expected_keys.loc[:, keys].copy()
    for model_name in models:
        candidate = model_predictions[model_name]
        if candidate.duplicated(keys).any():
            raise ValueError("model predictions contain duplicate keys")
        combined = combined.merge(
            candidate[keys + ["prediction"]].rename(
                columns={"prediction": f"prediction__{model_name}"}
            ),
            on=keys,
            how="left",
            validate="one_to_one",
            sort=False,
        )
    prediction_columns = [f"prediction__{model_name}" for model_name in models]
    if combined[prediction_columns].isna().any().any():
        raise ValueError("ensemble model prediction coverage is incomplete")
    final_prediction = np.zeros(len(combined), dtype=float)
    for horizon in FINAL_OOF_HORIZONS:
        mask = combined["forecast_step"].to_numpy() == horizon
        horizon_weights = weights[f"h{horizon}"]
        matrix = combined.loc[mask, prediction_columns].to_numpy(dtype=float)
        vector = np.asarray([horizon_weights[model] for model in models], dtype=float)
        final_prediction[mask] = matrix @ vector
    if not np.isfinite(final_prediction).all():
        raise ValueError("final ensemble predictions must be finite")
    result = combined.loc[:, keys].copy()
    result["prediction"] = final_prediction
    return result


def format_submission_predictions(
    valid_long_predictions: pd.DataFrame,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
    *,
    history_length: int,
    forecast_length: int,
    horizons: Sequence[int] = FINAL_OOF_HORIZONS,
) -> pd.DataFrame:
    """Return one source-ordered row per prediction origin with one column per horizon."""
    ordered = canonicalize_panel(test_panel, schema)
    submission_origin_step = "_submission_origin_step"
    origin_pieces = []
    for _, group in ordered.groupby(schema.entity_col, sort=False):
        origins = group.iloc[history_length : history_length + forecast_length][
            [schema.entity_col, schema.time_col, ORIGINAL_ROW_ORDER_COL]
        ].copy()
        if len(origins) != forecast_length:
            raise ValueError("test panel does not contain every prediction origin")
        origins[submission_origin_step] = np.arange(1, forecast_length + 1)
        origin_pieces.append(origins)
    submission = (
        pd.concat(origin_pieces, ignore_index=True)
        .sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")
        .reset_index(drop=True)
    )
    key_columns = [schema.entity_col, schema.time_col]
    if submission.duplicated(key_columns).any():
        raise ValueError("submission origin keys are not unique")
    for horizon in horizons:
        column = f"prediction_h{int(horizon)}"
        horizon_predictions = valid_long_predictions.loc[
            valid_long_predictions["forecast_step"] == int(horizon),
            key_columns + ["prediction"],
        ].rename(columns={"prediction": column})
        if horizon_predictions.duplicated(key_columns).any():
            raise ValueError(f"duplicate valid predictions for horizon {int(horizon)}")
        submission = submission.merge(
            horizon_predictions,
            on=key_columns,
            how="left",
            validate="one_to_one",
            sort=False,
        )
    submission = submission.sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")
    entity_count = test_panel[schema.entity_col].nunique()
    if len(submission) != entity_count * int(forecast_length):
        raise ValueError("submission row coverage is incomplete")
    expected_valid = valid_rows_per_horizon(forecast_length, horizons)
    for horizon in horizons:
        column = f"prediction_h{int(horizon)}"
        valid_mask = submission[submission_origin_step] <= int(forecast_length) - int(horizon)
        if not np.isfinite(submission.loc[valid_mask, column]).all():
            raise ValueError(f"submission has missing valid predictions for horizon {int(horizon)}")
        if submission.loc[~valid_mask, column].notna().any():
            raise ValueError(f"submission has predictions beyond the event end for horizon {int(horizon)}")
        finite_count = int(np.isfinite(submission[column]).sum())
        expected_count = entity_count * expected_valid[int(horizon)]
        if finite_count != expected_count:
            raise ValueError(f"submission valid-tail coverage is incorrect for horizon {int(horizon)}")
    return submission.drop(
        columns=[ORIGINAL_ROW_ORDER_COL, submission_origin_step]
    ).reset_index(drop=True)


def run_locked_production(
    train_panel: pd.DataFrame,
    test_panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    final_oof_dir: str | Path,
    ensemble_dir: str | Path,
    output_dir: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    contract = load_locked_production_contract(
        schema,
        config,
        final_oof_dir,
        ensemble_dir,
    )
    validate_panel(
        train_panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        require_targets=True,
    )
    validate_panel(
        test_panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        require_targets=False,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    persistence_feature = f"hist__{schema.observed_history_cols[0]}__last"
    seed = int(config["seed"])
    threads = int(config["runtime"].get("cpu_threads", 4))
    input_cache: dict[str, dict[str, Any]] = {}
    model_outputs: dict[str, pd.DataFrame] = {}
    provenance_models: dict[str, dict[str, Any]] = {}

    def prepared_inputs(feature_set: str) -> dict[str, Any]:
        if feature_set not in input_cache:
            use_stress = feature_set == "stress"
            train_design = build_scoring_design(
                train_panel, schema, config, include_target=True, stress=use_stress
            )
            test_design = build_scoring_design(
                test_panel, schema, config, include_target=False, stress=use_stress
            )
            features = select_feature_columns(train_design, schema, feature_set)
            train_inputs = split_model_inputs(
                train_design,
                schema,
                feature_columns=features,
                include_target=True,
            )
            test_inputs = split_model_inputs(
                test_design,
                schema,
                feature_columns=features,
                include_target=False,
            )
            if list(train_inputs.X.columns) != list(test_inputs.X.columns):
                raise ValueError("training and inference feature column ordering differs")
            input_cache[feature_set] = {
                "features": features,
                "feature_sha256": canonical_json_sha256(features),
                "train": train_inputs,
                "test": test_inputs,
                "expected_keys": _expected_prediction_keys(
                    test_inputs.metadata,
                    test_panel=test_panel,
                    schema=schema,
                    horizons=contract["horizons"],
                ),
            }
        return input_cache[feature_set]

    for model_name in contract["selected_models"]:
        locked_metadata = contract["model_metadata"][model_name]
        feature_set_map = contract["feature_set_by_horizon"][model_name]
        formulation_map = contract["formulation_by_horizon"][model_name]
        feature_hashes = locked_metadata["feature_sha256_by_horizon"]
        required_feature_sets = set(feature_set_map.values())
        for feature_set in required_feature_sets:
            prepared = prepared_inputs(feature_set)
            for horizon_key, selected_feature_set in feature_set_map.items():
                if selected_feature_set != feature_set:
                    continue
                if prepared["feature_sha256"] != feature_hashes[horizon_key]:
                    raise ValueError("production feature columns do not match locked OOF design")
        reference_feature_set = feature_set_map[f"h{FINAL_OOF_HORIZONS[0]}"]
        expected_keys = prepared_inputs(reference_feature_set)["expected_keys"]
        key_columns = [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
        for feature_set in required_feature_sets:
            candidate_keys = prepared_inputs(feature_set)["expected_keys"]
            pd.testing.assert_frame_equal(
                expected_keys[key_columns],
                candidate_keys[key_columns],
                check_dtype=False,
                check_exact=True,
            )
        source_predictions: dict[str, pd.DataFrame] = {}
        source_manifest: dict[str, dict[str, Any]] = {}
        source_key_map: dict[str, str] = {}

        def create_model():
            candidate = make_model(
                model_name,
                seed=seed,
                threads=threads,
                persistence_feature=persistence_feature,
            )
            if model_parameter_sha256(candidate) != locked_metadata["model_parameter_sha256"]:
                raise ValueError("production model parameters do not match locked OOF parameters")
            return candidate

        shared_feature_sets = sorted(
            {
                feature_set_map[horizon_key]
                for horizon_key, formulation in formulation_map.items()
                if formulation == "S"
            }
        )
        for feature_set in shared_feature_sets:
            prepared = prepared_inputs(feature_set)
            train_inputs = prepared["train"]
            test_inputs = prepared["test"]
            features = prepared["features"]
            feature_sha256 = prepared["feature_sha256"]
            model = create_model()
            model.fit(train_inputs.X, train_inputs.y)
            shared_horizons = [
                horizon
                for horizon in FINAL_OOF_HORIZONS
                if formulation_map[f"h{horizon}"] == "S"
                and feature_set_map[f"h{horizon}"] == feature_set
            ]
            test_mask = test_inputs.metadata["forecast_step"].isin(shared_horizons)
            source_key = "shared" if len(shared_feature_sets) == 1 else f"shared__{feature_set}"
            source_frame = _source_prediction_frame(
                test_inputs.metadata.loc[test_mask],
                model.predict(test_inputs.X.loc[test_mask]),
                test_panel=test_panel,
                schema=schema,
                source_type=source_key,
            )
            source_dir = output / "refit" / model_name / source_key
            source_dir.mkdir(parents=True, exist_ok=True)
            bundle = {
                "model": model,
                "model_name": model_name,
                "source_type": "shared",
                "horizons": shared_horizons,
                "features": features,
                "feature_set": feature_set,
                "feature_sha256": feature_sha256,
                "model_parameter_manifest": model_parameter_manifest(model),
                "schema": schema,
                "config": config,
            }
            joblib.dump(bundle, source_dir / "model.joblib")
            _write_json(
                source_dir / "provenance.json",
                {
                    key: value
                    for key, value in bundle.items()
                    if key not in {"model", "schema", "config", "features"}
                }
                | {
                    "features": features,
                    "model_parameter_sha256": model_parameter_sha256(model),
                },
            )
            prediction_path = output / "source_predictions" / model_name / f"{source_key}.csv"
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            source_frame.to_csv(prediction_path, index=False)
            source_predictions[source_key] = source_frame
            source_manifest[source_key] = {
                "horizons": shared_horizons,
                "feature_set": feature_set,
                "formulation": "S",
                "model": str(source_dir.relative_to(output) / "model.joblib"),
                "predictions": str(prediction_path.relative_to(output)),
            }
            for horizon in shared_horizons:
                source_key_map[f"h{horizon}"] = source_key

        for horizon in FINAL_OOF_HORIZONS:
            horizon_key = f"h{horizon}"
            if formulation_map[horizon_key] != "H":
                continue
            feature_set = feature_set_map[horizon_key]
            prepared = prepared_inputs(feature_set)
            train_inputs = prepared["train"]
            test_inputs = prepared["test"]
            features = prepared["features"]
            feature_sha256 = prepared["feature_sha256"]
            model = create_model()
            train_mask = train_inputs.metadata["forecast_step"].to_numpy() == horizon
            test_mask = test_inputs.metadata["forecast_step"].to_numpy() == horizon
            if not train_mask.any() or not test_mask.any():
                raise ValueError(f"missing required design rows for {horizon_key}")
            model.fit(train_inputs.X.loc[train_mask], train_inputs.y.loc[train_mask])
            source_frame = _source_prediction_frame(
                test_inputs.metadata.loc[test_mask],
                model.predict(test_inputs.X.loc[test_mask]),
                test_panel=test_panel,
                schema=schema,
                source_type=horizon_key,
            )
            source_dir = output / "refit" / model_name / horizon_key
            source_dir.mkdir(parents=True, exist_ok=True)
            bundle = {
                "model": model,
                "model_name": model_name,
                "source_type": "horizon_specific",
                "horizon": horizon,
                "features": features,
                "feature_set": feature_set,
                "feature_sha256": feature_sha256,
                "model_parameter_manifest": model_parameter_manifest(model),
                "schema": schema,
                "config": config,
            }
            joblib.dump(bundle, source_dir / "model.joblib")
            _write_json(
                source_dir / "provenance.json",
                {
                    key: value
                    for key, value in bundle.items()
                    if key not in {"model", "schema", "config", "features"}
                }
                | {
                    "features": features,
                    "model_parameter_sha256": model_parameter_sha256(model),
                },
            )
            prediction_path = output / "source_predictions" / model_name / f"{horizon_key}.csv"
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            source_frame.to_csv(prediction_path, index=False)
            source_predictions[horizon_key] = source_frame
            source_manifest[horizon_key] = {
                "horizons": [horizon],
                "feature_set": feature_set,
                "formulation": "H",
                "model": str(source_dir.relative_to(output) / "model.joblib"),
                "predictions": str(prediction_path.relative_to(output)),
            }
            source_key_map[horizon_key] = horizon_key

        if progress is not None:
            progress(f"stage=final_refit model={model_name} status=success")
        composed = compose_model_predictions(
            source_predictions,
            formulation_map,
            expected_keys,
            schema=schema,
            source_key_map=source_key_map,
            feature_set_map=feature_set_map,
        )
        model_path = output / "model_predictions" / f"{model_name}.csv"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        composed.to_csv(model_path, index=False)
        model_outputs[model_name] = composed
        provenance_models[model_name] = {
            "feature_set_map": feature_set_map,
            "feature_sha256": feature_hashes,
            "model_parameter_sha256": locked_metadata["model_parameter_sha256"],
            "formulation_map": formulation_map,
            "locked_source_map": contract["source_map"][model_name],
            "sources": source_manifest,
            "composed_predictions": str(model_path.relative_to(output)),
        }
        if progress is not None:
            progress(f"stage=test_inference model={model_name} status=success")

    reference_model = contract["selected_models"][0]
    reference_keys = model_outputs[reference_model][
        [schema.entity_col, schema.time_col, TARGET_TIME_COL, "forecast_step"]
    ]
    final_long = apply_locked_ensemble(
        model_outputs,
        contract["weights"],
        reference_keys,
        schema=schema,
    )
    if final_long.duplicated([schema.entity_col, schema.time_col, "forecast_step"]).any():
        raise ValueError("final long predictions contain duplicate origin/horizon keys")
    final_long.to_csv(output / "final_predictions_long.csv", index=False)
    final_predictions = format_submission_predictions(
        final_long,
        test_panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
        horizons=contract["horizons"],
    )
    final_predictions.to_csv(output / "final_predictions.csv", index=False)
    if progress is not None:
        progress("stage=final_ensemble status=success")

    provenance = {
        "status": "complete",
        "mode": "locked_production_replay",
        "selected_models": contract["selected_models"],
        "feature_set_map": contract["feature_set_map"],
        "formulation_map": contract["formulation_map"],
        "source_map": contract["source_map"],
        "horizons": contract["horizons"],
        "task_layout": contract["status"]["task_layout"],
        "seed": seed,
        "config_sha256": contract["status"]["config_sha256"],
        "schema_sha256": contract["status"]["schema_sha256"],
        "fold_sha256": contract["status"]["fold_sha256"],
        "ensemble_spec_sha256": contract["ensemble_spec_sha256"],
        "models": provenance_models,
        "final_predictions": "final_predictions.csv",
        "final_predictions_long": "final_predictions_long.csv",
        "row_order_restored": True,
        "target_used_for_inference": False,
        "ensemble_reoptimized_on_test": False,
    }
    _write_json(output / "provenance.json", provenance)
    status = {
        "status": "complete",
        "mode": "locked_production_replay",
        "models": contract["selected_models"],
        "horizons": contract["horizons"],
        "task_layout": contract["status"]["task_layout"],
        "prediction_rows": int(len(final_predictions)),
        "valid_prediction_cells": int(len(final_long)),
        "total_prediction_cells": int(
            len(final_predictions) * len(contract["horizons"])
        ),
        "provenance_sha256": file_sha256(output / "provenance.json"),
    }
    _write_json(output / "status.json", status)
    return status
