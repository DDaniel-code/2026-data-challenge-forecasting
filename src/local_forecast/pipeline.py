from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .ensemble import crossfit_blend
from .features import TARGET_TIME_COL, valid_rows_per_horizon
from .indexing import assert_entity_disjoint, make_entity_folds
from .locking import canonical_json_sha256, model_parameter_manifest, model_parameter_sha256
from .metrics import rmse
from .models.factory import make_model
from .model_design import split_model_inputs
from .schema import ForecastSchema
from .training.oof import run_horizon_specific_oof, run_oof
from .workflows import build_scoring_design, numeric_feature_columns


EXPERIMENTS = {
    "E0_zero": ("zero", "basic"),
    "E0_persistence": ("persistence", "basic"),
    "E1_ridge": ("ridge", "stress"),
    "E2_extra_trees": ("extra_trees", "basic"),
    "E3_lightgbm": ("lightgbm", "basic"),
    "E4_catboost": ("catboost", "basic"),
    "E5_lightgbm_history": ("lightgbm", "history"),
    "E6_lightgbm_stress": ("lightgbm", "stress"),
    "E7_hurdle": ("hurdle", "stress"),
}

FINAL_SUPPORTED_MODELS = ("ridge", "extra_trees", "lightgbm", "catboost", "hurdle")
FINAL_OOF_HORIZONS = (1, 6, 24, 48)
FINAL_FEATURE_SETS = ("basic", "stress")
FINAL_FORMULATIONS = ("S", "H")
DEFAULT_FINAL_FEATURE_SET = "stress"
DEFAULT_FINAL_FORMULATION = "S"


def parse_final_feature_set_map(specification: str | None) -> dict[str, str]:
    """Parse ``model=basic|stress`` entries from the final-OOF CLI."""
    if not specification or not specification.strip():
        return {}
    result: dict[str, str] = {}
    for raw_entry in specification.split(","):
        model_name, separator, feature_set = raw_entry.strip().partition("=")
        if not separator or not model_name or not feature_set:
            raise ValueError("feature-set map entries must use MODEL=basic|stress")
        if model_name in result:
            raise ValueError(f"duplicate feature-set map entry for {model_name!r}")
        if feature_set not in FINAL_FEATURE_SETS:
            raise ValueError(
                f"unsupported feature set {feature_set!r} for {model_name!r}; "
                f"choose from {FINAL_FEATURE_SETS}"
            )
        result[model_name] = feature_set
    return result


def parse_final_formulation_map(specification: str | None) -> dict[str, dict[int, str]]:
    """Parse ``model=h1:S,h6:S,h24:H,h48:H`` entries from the final-OOF CLI."""
    if not specification or not specification.strip():
        return {}
    result: dict[str, dict[int, str]] = {}
    expected_horizons = set(FINAL_OOF_HORIZONS)
    for raw_model_entry in specification.split(";"):
        model_name, separator, raw_horizons = raw_model_entry.strip().partition("=")
        if not separator or not model_name or not raw_horizons:
            raise ValueError(
                "formulation-map entries must use "
                "MODEL=h1:S,h6:S,h24:H,h48:H"
            )
        if model_name in result:
            raise ValueError(f"duplicate formulation-map entry for {model_name!r}")
        horizon_map: dict[int, str] = {}
        for raw_horizon_entry in raw_horizons.split(","):
            horizon_label, horizon_separator, formulation = raw_horizon_entry.strip().partition(":")
            if not horizon_separator or not horizon_label.startswith("h"):
                raise ValueError(
                    "formulation-map horizons must use h1:S,h6:S,h24:H,h48:H"
                )
            try:
                horizon = int(horizon_label[1:])
            except ValueError as exc:
                raise ValueError(f"invalid horizon label {horizon_label!r}") from exc
            if horizon in horizon_map:
                raise ValueError(
                    f"duplicate horizon h{horizon} for formulation map {model_name!r}"
                )
            if formulation not in FINAL_FORMULATIONS:
                raise ValueError(
                    f"unsupported formulation {formulation!r}; choose from {FINAL_FORMULATIONS}"
                )
            horizon_map[horizon] = formulation
        if set(horizon_map) != expected_horizons:
            raise ValueError(
                f"formulation map for {model_name!r} must specify exactly "
                f"{list(FINAL_OOF_HORIZONS)}"
            )
        result[model_name] = horizon_map
    return result


def _normalize_final_decisions(
    selected_models: Sequence[str],
    feature_set_map: Mapping[str, str] | None,
    formulation_map: Mapping[str, Mapping[int, str]] | None,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, dict[int, str]]]:
    models = tuple(dict.fromkeys(str(name).strip() for name in selected_models if str(name).strip()))
    if not models:
        raise ValueError("final OOF requires at least one selected model")
    unknown_models = sorted(set(models) - set(FINAL_SUPPORTED_MODELS))
    if unknown_models:
        raise ValueError(f"unsupported final OOF models: {unknown_models}")
    raw_feature_sets = dict(feature_set_map or {})
    raw_formulations = dict(formulation_map or {})
    unselected = sorted((set(raw_feature_sets) | set(raw_formulations)) - set(models))
    if unselected:
        raise ValueError(f"final OOF maps contain unselected models: {unselected}")

    resolved_feature_sets: dict[str, str] = {}
    resolved_formulations: dict[str, dict[int, str]] = {}
    for model_name in models:
        feature_set = raw_feature_sets.get(model_name, DEFAULT_FINAL_FEATURE_SET)
        if feature_set not in FINAL_FEATURE_SETS:
            raise ValueError(
                f"unsupported feature set {feature_set!r} for {model_name!r}; "
                f"choose from {FINAL_FEATURE_SETS}"
            )
        resolved_feature_sets[model_name] = feature_set
        supplied = raw_formulations.get(model_name)
        if supplied is None:
            resolved_formulations[model_name] = {
                horizon: DEFAULT_FINAL_FORMULATION for horizon in FINAL_OOF_HORIZONS
            }
            continue
        normalized = {int(horizon): str(value) for horizon, value in supplied.items()}
        if set(normalized) != set(FINAL_OOF_HORIZONS):
            raise ValueError(
                f"formulation map for {model_name!r} must specify exactly "
                f"{list(FINAL_OOF_HORIZONS)}"
            )
        invalid = sorted(set(normalized.values()) - set(FINAL_FORMULATIONS))
        if invalid:
            raise ValueError(
                f"unsupported formulations for {model_name!r}: {invalid}; "
                f"choose from {FINAL_FORMULATIONS}"
            )
        resolved_formulations[model_name] = {
            horizon: normalized[horizon] for horizon in FINAL_OOF_HORIZONS
        }
    return models, resolved_feature_sets, resolved_formulations


def select_feature_columns(design: pd.DataFrame, schema: ForecastSchema, kind: str) -> list[str]:
    all_features = numeric_feature_columns(design, schema)
    if kind == "stress":
        return all_features
    basic = [
        col
        for col in all_features
        if col == "forecast_step"
        or col in {"future__origin_step", "future__target_step"}
        or (col.startswith("future__") and (col.endswith("__current") or col.endswith("__sin") or col.endswith("__cos")))
        or (col.startswith("hist__") and (col.endswith("__last") or col.endswith("__mean")))
    ]
    if kind == "basic":
        return basic
    if kind == "history":
        return [
            col
            for col in all_features
            if col in basic or col.startswith("hist__") or col.startswith("derived__")
        ]
    raise ValueError(f"unknown feature set {kind!r}")


def _metric_summary(
    oof: pd.DataFrame,
    prediction_col: str,
    horizons: Sequence[int],
    *,
    pooled_label: str = "pooled_trajectory_rmse",
) -> dict:
    result = {pooled_label: rmse(oof["target"], oof[prediction_col]), "horizons": {}}
    for horizon in horizons:
        subset = oof[oof["forecast_step"] == int(horizon)]
        result["horizons"][f"h{int(horizon)}"] = rmse(subset["target"], subset[prediction_col])
    return result


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _feature_hash(features: Sequence[str]) -> str:
    payload = json.dumps(list(features), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _serializable_formulation_map(formulation_map: Mapping[int, str]) -> dict[str, str]:
    return {f"h{horizon}": formulation_map[horizon] for horizon in FINAL_OOF_HORIZONS}


def _compose_final_oof(
    *,
    shared: pd.DataFrame | None,
    horizon_specific: pd.DataFrame | None,
    formulation_map: Mapping[int, str],
    entity_col: str,
    time_col: str,
    expected_entities: int,
    forecast_length: int,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    per_entity_counts = valid_rows_per_horizon(forecast_length, FINAL_OOF_HORIZONS)
    for horizon in FINAL_OOF_HORIZONS:
        formulation = formulation_map[horizon]
        source = shared if formulation == "S" else horizon_specific
        if source is None:
            raise AssertionError(
                f"missing {formulation} source OOF required for horizon {horizon}"
            )
        piece = source.loc[source["forecast_step"] == horizon].copy()
        expected_horizon_rows = expected_entities * per_entity_counts[horizon]
        if len(piece) != expected_horizon_rows:
            raise AssertionError(
                f"source OOF coverage for horizon {horizon} is {len(piece)}, "
                f"expected {expected_horizon_rows}"
            )
        piece["formulation"] = formulation
        piece["source_oof"] = (
            "shared_trajectory_oof.csv"
            if formulation == "S"
            else "horizon_specific_oof.csv"
        )
        pieces.append(piece)
    composed = pd.concat(pieces, ignore_index=True).sort_values(
        [entity_col, time_col, "forecast_step"], kind="stable"
    ).reset_index(drop=True)
    if composed.duplicated([entity_col, time_col, "forecast_step"]).any():
        raise AssertionError("composed final OOF has duplicate entity/origin/horizon rows")
    expected_rows = expected_entities * sum(per_entity_counts.values())
    if len(composed) != expected_rows:
        raise AssertionError(
            f"composed final OOF has {len(composed)} rows, expected {expected_rows}"
        )
    expected_formulations = composed["forecast_step"].map(formulation_map)
    if not composed["formulation"].equals(expected_formulations):
        raise AssertionError("composed final OOF formulation provenance does not match request")
    if composed.groupby(entity_col, sort=False)["fold"].nunique().max() != 1:
        raise AssertionError("composed final OOF does not preserve entity-disjoint fold assignment")
    if not np.isfinite(composed[["target", "prediction"]].to_numpy()).all():
        raise AssertionError("composed final OOF contains non-finite targets or predictions")
    return composed


def _smoke_holdout_folds(panel: pd.DataFrame, schema: ForecastSchema, seed: int) -> pd.DataFrame:
    entities = panel[schema.entity_col].drop_duplicates().to_numpy(copy=True)
    if len(entities) < 3:
        raise ValueError("one-fold smoke requires at least three entities")
    rng = np.random.default_rng(seed)
    rng.shuffle(entities)
    valid_count = max(1, int(np.ceil(len(entities) * 0.2)))
    valid = set(entities[:valid_count])
    result = pd.DataFrame({schema.entity_col: entities})
    result["fold"] = [0 if entity in valid else -1 for entity in entities]
    return result.sort_values(schema.entity_col, kind="stable").reset_index(drop=True)


def run_one_fold_smoke(
    panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    output_dir: str | Path,
) -> dict:
    """Single entity holdout for plumbing only; this is deliberately not OOF."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    design = build_scoring_design(panel, schema, config, include_target=True, stress=True)
    folds = _smoke_holdout_folds(panel, schema, int(config["seed"]))
    folds.to_csv(output / "folds.csv", index=False)
    fold_map = folds.set_index(schema.entity_col)["fold"]
    valid_mask = design[schema.entity_col].map(fold_map).to_numpy() == 0
    train_mask = ~valid_mask
    assert_entity_disjoint(
        design.loc[train_mask, schema.entity_col].unique(), design.loc[valid_mask, schema.entity_col].unique()
    )
    features = select_feature_columns(design, schema, "stress")
    model_inputs = split_model_inputs(
        design,
        schema,
        feature_columns=features,
        include_target=True,
    )
    persistence_feature = f"hist__{schema.observed_history_cols[0]}__last"
    summary = {"mode": "one_fold_smoke", "warning": "not_valid_for_model_selection", "models": {}}
    for name in ("ridge", "lightgbm", "catboost"):
        started = time.time()
        try:
            model = make_model(
                name,
                seed=int(config["seed"]),
                threads=int(config["runtime"].get("cpu_threads", 4)),
                smoke=True,
                persistence_feature=persistence_feature,
            )
            model.fit(model_inputs.X.loc[train_mask], model_inputs.y.loc[train_mask])
            prediction = model.predict(model_inputs.X.loc[valid_mask])
            result = design.loc[
                valid_mask,
                [
                    schema.entity_col,
                    schema.time_col,
                    TARGET_TIME_COL,
                    "forecast_step",
                    schema.target_col,
                ],
            ].copy()
            result["prediction"] = prediction
            result["fold"] = 0
            result.to_csv(output / f"{name}_validation_predictions.csv", index=False)
            import joblib

            checkpoint = output / "checkpoints" / f"{name}.joblib"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, checkpoint)
            summary["models"][name] = {
                "status": "success",
                "elapsed_seconds": time.time() - started,
                **_metric_summary(result.rename(columns={schema.target_col: "target"}), "prediction", config["horizons"]),
            }
            print(f"stage=private_smoke model={name} status=success")
        except ImportError as exc:
            summary["models"][name] = {"status": "skipped", "reason": str(exc)}
            print(f"stage=private_smoke model={name} status=skipped")
    if summary["models"].get("ridge", {}).get("status") != "success":
        raise RuntimeError("required Ridge smoke model failed")
    _write_json(output / "metrics.json", summary)
    _write_json(output / "status.json", {"status": "complete", "mode": "one_fold_smoke"})
    return summary


def run_grouped_experiments(
    panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    output_dir: str | Path,
    *,
    folds_count: int,
    final_oof: bool = False,
    selected_models: Sequence[str] = (),
    experiment_ids: Sequence[str] = (),
    include_ablation: bool = True,
    final_feature_set_map: Mapping[str, str] | None = None,
    final_formulation_map: Mapping[str, Mapping[int, str]] | None = None,
) -> dict:
    if final_oof and folds_count != 5:
        raise ValueError("locked final OOF requires exactly --folds 5")
    if not final_oof and folds_count != 3:
        raise ValueError("development CV requires exactly --folds 3")
    if final_oof and not selected_models:
        raise ValueError("final OOF requires an explicit selected model list")
    if not final_oof and (final_feature_set_map or final_formulation_map):
        raise ValueError("final feature/formulation maps require final_oof=True")
    resolved_models: tuple[str, ...] = tuple(selected_models)
    resolved_feature_sets: dict[str, str] = {}
    resolved_formulations: dict[str, dict[int, str]] = {}
    if final_oof:
        resolved_models, resolved_feature_sets, resolved_formulations = _normalize_final_decisions(
            selected_models,
            final_feature_set_map,
            final_formulation_map,
        )
    mode = "final_oof" if final_oof else "development_cv"
    config_sha256 = canonical_json_sha256(config)
    schema_sha256 = canonical_json_sha256(schema.to_dict())
    task_layout = {
        "origins_per_entity": int(config["forecast_length"]),
        "valid_rows_per_horizon": {
            f"h{horizon}": count
            for horizon, count in valid_rows_per_horizon(
                int(config["forecast_length"]), FINAL_OOF_HORIZONS
            ).items()
        },
        "tail_policy": "drop_invalid_targets",
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    folds = make_entity_folds(
        panel,
        schema.entity_col,
        folds_count,
        stratify_cols=schema.stratify_cols,
        seed=int(config["seed"]),
    )
    folds_csv = folds.to_csv(index=False)
    fold_hash = hashlib.sha256(folds_csv.encode("utf-8")).hexdigest()
    (output / "folds.csv").write_text(folds_csv, encoding="utf-8")
    _write_json(
        output / "fold_lock.json",
        {
            "mode": mode,
            "folds": folds_count,
            "seed": int(config["seed"]),
            "sha256": fold_hash,
        },
    )
    full_design = build_scoring_design(panel, schema, config, include_target=True, stress=True)
    basic_design = build_scoring_design(panel, schema, config, include_target=True, stress=False)
    persistence_feature = f"hist__{schema.observed_history_cols[0]}__last"
    experiment_plan = (
        {
            f"FINAL_{name}": (name, resolved_feature_sets[name])
            for name in resolved_models
        }
        if final_oof
        else {
            name: EXPERIMENTS[name]
            for name in (tuple(experiment_ids) or tuple(EXPERIMENTS))
        }
    )
    summary = {"mode": mode, "folds": folds_count, "models": {}}
    if final_oof:
        summary["feature_set_map"] = resolved_feature_sets
        summary["formulation_map"] = {
            model_name: _serializable_formulation_map(resolved_formulations[model_name])
            for model_name in resolved_models
        }
    successful_oof: dict[str, pd.DataFrame] = {}
    for experiment_id, (model_name, feature_kind) in experiment_plan.items():
        started = time.time()
        design = full_design if feature_kind == "stress" else basic_design
        features = select_feature_columns(design, schema, feature_kind)
        try:
            model = make_model(
                model_name,
                seed=int(config["seed"]),
                threads=int(config["runtime"].get("cpu_threads", 4)),
                persistence_feature=persistence_feature,
            )
            if final_oof:
                model_formulations = resolved_formulations[model_name]
                locked_model_manifest = model_parameter_manifest(model)
                locked_model_sha256 = model_parameter_sha256(model)
                required = set(model_formulations.values())
                source_output = output / "sources" / model_name
                source_output.mkdir(parents=True, exist_ok=True)
                source_shared: pd.DataFrame | None = None
                source_horizon_specific: pd.DataFrame | None = None
                source_files: dict[str, str] = {}
                if "S" in required:
                    source_shared = run_oof(
                        design,
                        folds,
                        model,
                        entity_col=schema.entity_col,
                        target_col=schema.target_col,
                        feature_cols=features,
                        prediction_col="prediction",
                        model_dir=output / "checkpoints" / experiment_id / "shared",
                        metadata_cols=(schema.time_col, TARGET_TIME_COL),
                    ).rename(columns={schema.target_col: "target"})
                    source_shared.to_csv(source_output / "shared_trajectory_oof.csv", index=False)
                    source_files["S"] = "shared_trajectory_oof.csv"
                if "H" in required:
                    model_parameters = model.get_params(deep=False)

                    def estimator_factory(_horizon: int):
                        candidate = make_model(
                            model_name,
                            seed=int(config["seed"]),
                            threads=int(config["runtime"].get("cpu_threads", 4)),
                            persistence_feature=persistence_feature,
                        )
                        if candidate.get_params(deep=False) != model_parameters:
                            raise AssertionError(
                                "shared and horizon-specific model parameters differ"
                            )
                        return candidate

                    required_horizons = tuple(
                        horizon
                        for horizon in FINAL_OOF_HORIZONS
                        if model_formulations[horizon] == "H"
                    )
                    source_horizon_specific = run_horizon_specific_oof(
                        design,
                        folds,
                        estimator_factory,
                        horizons=required_horizons,
                        entity_col=schema.entity_col,
                        target_col=schema.target_col,
                        feature_cols=features,
                        model_dir=output / "checkpoints" / experiment_id / "horizon_specific",
                        metadata_cols=(schema.time_col, TARGET_TIME_COL),
                    ).rename(columns={schema.target_col: "target"})
                    source_horizon_specific.to_csv(
                        source_output / "horizon_specific_oof.csv", index=False
                    )
                    source_files["H"] = "horizon_specific_oof.csv"
                oof = _compose_final_oof(
                    shared=source_shared,
                    horizon_specific=source_horizon_specific,
                    formulation_map=model_formulations,
                    entity_col=schema.entity_col,
                    time_col=schema.time_col,
                    expected_entities=len(folds),
                    forecast_length=int(config["forecast_length"]),
                )
                feature_sha256 = _feature_hash(features)
                decision_metadata = {
                    "model": model_name,
                    "feature_set": feature_kind,
                    "feature_count": len(features),
                    "feature_sha256": feature_sha256,
                    "fold_sha256": fold_hash,
                    "config_sha256": config_sha256,
                    "schema_sha256": schema_sha256,
                    "seed": int(config["seed"]),
                    "folds": folds_count,
                    "horizons": list(FINAL_OOF_HORIZONS),
                    "task_layout": task_layout,
                    "formulation_map": _serializable_formulation_map(model_formulations),
                    "model_parameter_manifest": locked_model_manifest,
                    "model_parameter_sha256": locked_model_sha256,
                    "source_oofs": source_files,
                    "source_feature_sha256": {
                        source: feature_sha256 for source in source_files
                    },
                    "source_fold_sha256": {source: fold_hash for source in source_files},
                    "composed_oof": f"{experiment_id}_oof.csv",
                    "provenance_validated": True,
                }
                _write_json(source_output / "metadata.json", decision_metadata)
                metric_horizons = FINAL_OOF_HORIZONS
            else:
                oof = run_oof(
                    design,
                    folds,
                    model,
                    entity_col=schema.entity_col,
                    target_col=schema.target_col,
                    feature_cols=features,
                    prediction_col="prediction",
                    model_dir=output / "checkpoints" / experiment_id,
                    metadata_cols=(schema.time_col, TARGET_TIME_COL),
                ).rename(columns={schema.target_col: "target"})
                metric_horizons = config["horizons"]
            oof.to_csv(output / f"{experiment_id}_oof.csv", index=False)
            metrics = _metric_summary(oof, "prediction", metric_horizons)
            summary["models"][experiment_id] = {
                "status": "success",
                "model": model_name,
                "feature_set": feature_kind,
                "feature_count": len(features),
                "elapsed_seconds": time.time() - started,
                **metrics,
            }
            if final_oof:
                summary["models"][experiment_id].update(
                    {
                        "feature_sha256": feature_sha256,
                        "fold_sha256": fold_hash,
                        "model_parameter_sha256": locked_model_sha256,
                        "formulation_map": _serializable_formulation_map(model_formulations),
                        "source_oofs": source_files,
                        "provenance_validated": True,
                    }
                )
            successful_oof[experiment_id] = oof
            print(f"stage={mode} experiment={experiment_id} status=success")
        except ImportError as exc:
            summary["models"][experiment_id] = {
                "status": "skipped",
                "model": model_name,
                "reason": str(exc),
            }
            print(f"stage={mode} experiment={experiment_id} status=skipped")

    if not final_oof and include_ablation:
        ridge_features = select_feature_columns(full_design, schema, "stress")
        shared = successful_oof.get("E1_ridge")
        if shared is None:
            shared = run_oof(
                full_design,
                folds,
                make_model("ridge", seed=int(config["seed"])),
                entity_col=schema.entity_col,
                target_col=schema.target_col,
                feature_cols=ridge_features,
                metadata_cols=(schema.time_col, TARGET_TIME_COL),
            ).rename(columns={schema.target_col: "target"})
            shared.to_csv(output / "E9_shared_trajectory_oof.csv", index=False)
        separate = run_horizon_specific_oof(
            full_design,
            folds,
            lambda _: make_model("ridge", seed=int(config["seed"])),
            horizons=config["horizons"],
            entity_col=schema.entity_col,
            target_col=schema.target_col,
            feature_cols=ridge_features,
            metadata_cols=(schema.time_col, TARGET_TIME_COL),
        ).rename(columns={schema.target_col: "target"})
        separate.to_csv(output / "E9_horizon_specific_oof.csv", index=False)
        shared_at_horizons = shared[shared["forecast_step"].isin(config["horizons"])]
        summary["ablation"] = {
            "shared": _metric_summary(
                shared_at_horizons,
                "prediction",
                config["horizons"],
                pooled_label="pooled_requested_horizons_rmse_local_diagnostic",
            ),
            "horizon_specific": _metric_summary(
                separate,
                "prediction",
                config["horizons"],
                pooled_label="pooled_requested_horizons_rmse_local_diagnostic",
            ),
        }

    if final_oof:
        _build_final_ensemble(
            successful_oof,
            FINAL_OOF_HORIZONS,
            output,
            summary,
            schema.entity_col,
            schema.time_col,
        )
    required_success = any(item["status"] == "success" for item in summary["models"].values())
    if not required_success:
        raise RuntimeError("no requested model completed successfully")
    _write_json(output / "metrics.json", summary)
    _write_json(
        output / "status.json",
        {
            "status": "complete",
            "mode": mode,
            "folds": folds_count,
            "selected_models": list(resolved_models if final_oof else selected_models),
            **(
                {
                    "horizons": list(FINAL_OOF_HORIZONS),
                    "seed": int(config["seed"]),
                    "config_sha256": config_sha256,
                    "schema_sha256": schema_sha256,
                    "fold_sha256": fold_hash,
                    "task_layout": task_layout,
                    "feature_set_map": resolved_feature_sets,
                    "formulation_map": {
                        model_name: _serializable_formulation_map(
                            resolved_formulations[model_name]
                        )
                        for model_name in resolved_models
                    },
                }
                if final_oof
                else {}
            ),
        },
    )
    return summary


def _build_final_ensemble(
    successful_oof,
    horizons,
    output: Path,
    summary: dict,
    entity_col: str,
    time_col: str,
) -> None:
    if not successful_oof:
        return
    names = sorted(successful_oof)
    key_columns = [entity_col, time_col, TARGET_TIME_COL, "forecast_step", "fold", "target"]
    candidates = {
        name: successful_oof[name]
        .loc[successful_oof[name]["forecast_step"].isin(horizons)]
        .sort_values([entity_col, time_col, "forecast_step"], kind="stable")
        .reset_index(drop=True)
        for name in names
    }
    base = candidates[names[0]][key_columns].copy()
    prediction_cols = []
    for name in names:
        col = f"pred__{name}"
        candidate = candidates[name]
        if not base[key_columns].reset_index(drop=True).equals(candidate[key_columns].reset_index(drop=True)):
            raise AssertionError("model OOF rows are not exactly aligned for blending")
        base[col] = candidate["prediction"].to_numpy()
        prediction_cols.append(col)
    requested = base.copy()
    requested["ensemble_prediction"], weights = crossfit_blend(
        requested,
        prediction_cols=prediction_cols,
        target_col="target",
    )
    requested.to_csv(output / "ensemble_crossfit_oof.csv", index=False)
    summary["ensemble"] = {
        **_metric_summary(
            requested,
            "ensemble_prediction",
            horizons,
            pooled_label="pooled_requested_horizons_rmse_local_diagnostic",
        ),
        "prediction_columns": prediction_cols,
        "crossfit_weights": weights,
    }
