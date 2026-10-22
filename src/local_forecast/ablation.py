from __future__ import annotations

import hashlib
import json
from pathlib import Path
from collections.abc import Sequence

import pandas as pd

from .indexing import make_entity_folds
from .features import TARGET_TIME_COL
from .metrics import rmse
from .models.factory import make_model
from .schema import ForecastSchema
from .training.oof import run_horizon_specific_oof, run_oof
from .validate import validate_panel
from .workflows import build_scoring_design, numeric_feature_columns


ABLATION_HORIZONS = (1, 6, 24, 48)
SUPPORTED_ABLATION_MODELS = ("extra_trees", "lightgbm", "catboost", "ridge")
SUPPORTED_ABLATION_FEATURE_SETS = ("basic", "stress")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _per_horizon_metrics(frame: pd.DataFrame, horizons) -> dict[str, dict[str, float | int]]:
    metrics = {}
    for horizon in horizons:
        subset = frame.loc[frame["forecast_step"] == int(horizon)]
        if subset.empty:
            raise ValueError(f"no ablation predictions for horizon {horizon}")
        metrics[f"h{int(horizon)}"] = {
            "rmse": rmse(subset["target"], subset["prediction"]),
            "rows": int(len(subset)),
        }
    return metrics


def run_private_compatible_ablation(
    panel: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
    output_dir: str | Path,
    *,
    folds_count: int,
    model_names: Sequence[str] = ("ridge",),
    feature_set: str = "stress",
    smoke: bool = False,
) -> dict:
    """Compare shared and horizon-specific formulations under one locked data contract."""
    if int(folds_count) < 2:
        raise ValueError("ablation requires at least two entity-disjoint folds")
    if feature_set not in SUPPORTED_ABLATION_FEATURE_SETS:
        raise ValueError(
            f"unsupported feature_set {feature_set!r}; choose from {SUPPORTED_ABLATION_FEATURE_SETS}"
        )
    forecast_length = int(config["forecast_length"])
    if any(horizon > forecast_length for horizon in ABLATION_HORIZONS):
        raise ValueError("forecast_length must cover ablation horizons 1, 6, 24, and 48")
    requested_models = tuple(dict.fromkeys(str(name).strip() for name in model_names if str(name).strip()))
    if not requested_models:
        raise ValueError("ablation requires at least one model family")
    unknown = sorted(set(requested_models) - set(SUPPORTED_ABLATION_MODELS))
    if unknown:
        raise ValueError(
            f"unsupported ablation models: {unknown}; choose from {SUPPORTED_ABLATION_MODELS}"
        )
    validate_panel(
        panel,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=forecast_length,
        require_targets=True,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    folds = make_entity_folds(
        panel,
        schema.entity_col,
        int(folds_count),
        stratify_cols=schema.stratify_cols,
        seed=int(config["seed"]),
    )
    use_stress_features = feature_set == "stress"
    design = build_scoring_design(
        panel,
        schema,
        config,
        include_target=True,
        stress=use_stress_features,
    )
    features = numeric_feature_columns(design, schema)
    fold_csv = folds.to_csv(index=False)
    feature_payload = json.dumps(features, separators=(",", ":"))
    fold_hash = hashlib.sha256(fold_csv.encode("utf-8")).hexdigest()
    feature_hash = hashlib.sha256(feature_payload.encode("utf-8")).hexdigest()
    (output / "folds.csv").write_text(fold_csv, encoding="utf-8")
    _write_json(
        output / "feature_manifest.json",
        {
            "feature_count": len(features),
            "features": features,
            "feature_set": feature_set,
            "stress": use_stress_features,
            "sha256": feature_hash,
        },
    )
    seed = int(config["seed"])
    threads = int(config["runtime"].get("cpu_threads", 4))
    persistence_feature = f"hist__{schema.observed_history_cols[0]}__last"
    summary = {
        "mode": "private_compatible_ablation",
        "horizons": list(ABLATION_HORIZONS),
        "folds": int(folds_count),
        "fold_sha256": fold_hash,
        "feature_sha256": feature_hash,
        "feature_set": feature_set,
        "stress": use_stress_features,
        "models": {},
    }
    for model_name in requested_models:
        model_output = output / model_name
        model_output.mkdir(parents=True, exist_ok=True)
        shared_estimator = make_model(
            model_name,
            seed=seed,
            threads=threads,
            smoke=smoke,
            persistence_feature=persistence_feature,
        )
        model_parameters = shared_estimator.get_params(deep=False)

        def estimator_factory(_horizon: int):
            estimator = make_model(
                model_name,
                seed=seed,
                threads=threads,
                smoke=smoke,
                persistence_feature=persistence_feature,
            )
            if estimator.get_params(deep=False) != model_parameters:
                raise AssertionError("shared and horizon-specific model parameters differ")
            return estimator

        model_config = {
            "model_family": model_name,
            "factory": "local_forecast.models.factory.make_model",
            "seed": seed,
            "cpu_threads": min(max(threads, 1), 6),
            "smoke": bool(smoke),
            "feature_set": feature_set,
            "stress": use_stress_features,
            "parameters": model_parameters,
            "fold_sha256": fold_hash,
            "feature_sha256": feature_hash,
        }
        _write_json(model_output / "model_config.json", model_config)
        try:
            shared = run_oof(
                design,
                folds,
                shared_estimator,
                entity_col=schema.entity_col,
                target_col=schema.target_col,
                feature_cols=features,
                metadata_cols=(schema.time_col, TARGET_TIME_COL),
            ).rename(columns={schema.target_col: "target"})
            horizon_specific = run_horizon_specific_oof(
                design,
                folds,
                estimator_factory,
                horizons=ABLATION_HORIZONS,
                entity_col=schema.entity_col,
                target_col=schema.target_col,
                feature_cols=features,
                metadata_cols=(schema.time_col, TARGET_TIME_COL),
            ).rename(columns={schema.target_col: "target"})
            shared_requested = shared.loc[
                shared["forecast_step"].isin(ABLATION_HORIZONS)
            ].copy()
            metrics = {
                "mode": "private_compatible_ablation",
                "model_family": model_name,
                "horizons": list(ABLATION_HORIZONS),
                "folds": int(folds_count),
                "feature_set": feature_set,
                "stress": use_stress_features,
                "shared_absolute_future_trajectory": _per_horizon_metrics(
                    shared_requested,
                    ABLATION_HORIZONS,
                ),
                "horizon_specific_models": _per_horizon_metrics(
                    horizon_specific,
                    ABLATION_HORIZONS,
                ),
                "comparison_contract": {
                    "identical_entity_folds": True,
                    "identical_feature_columns": True,
                    "identical_preprocessing": True,
                    "identical_seed": True,
                    "identical_model_hyperparameters": True,
                    "fold_sha256": fold_hash,
                    "shared_feature_sha256": feature_hash,
                    "horizon_specific_feature_sha256": feature_hash,
                },
            }
            shared.to_csv(model_output / "shared_trajectory_oof.csv", index=False)
            horizon_specific.to_csv(
                model_output / "horizon_specific_oof.csv",
                index=False,
            )
            _write_json(model_output / "metrics.json", metrics)
            _write_json(
                model_output / "status.json",
                {
                    "status": "success",
                    "model_family": model_name,
                    "fold_sha256": fold_hash,
                    "feature_sha256": feature_hash,
                    "feature_set": feature_set,
                },
            )
            summary["models"][model_name] = {
                "status": "success",
                "artifact_directory": model_name,
                "fold_sha256": fold_hash,
                "feature_sha256": feature_hash,
                "feature_set": feature_set,
            }
        except ImportError as exc:
            _write_json(
                model_output / "status.json",
                {
                    "status": "skipped",
                    "model_family": model_name,
                    "reason": str(exc),
                    "fold_sha256": fold_hash,
                    "feature_sha256": feature_hash,
                    "feature_set": feature_set,
                },
            )
            summary["models"][model_name] = {
                "status": "skipped",
                "artifact_directory": model_name,
                "fold_sha256": fold_hash,
                "feature_sha256": feature_hash,
                "feature_set": feature_set,
            }
        except Exception as exc:
            _write_json(
                model_output / "status.json",
                {
                    "status": "failed",
                    "model_family": model_name,
                    "error_type": type(exc).__name__,
                    "reason": str(exc),
                    "fold_sha256": fold_hash,
                    "feature_sha256": feature_hash,
                    "feature_set": feature_set,
                },
            )
            summary["models"][model_name] = {
                "status": "failed",
                "artifact_directory": model_name,
                "fold_sha256": fold_hash,
                "feature_sha256": feature_hash,
                "feature_set": feature_set,
            }

    _write_json(output / "summary.json", summary)
    statuses = {item["status"] for item in summary["models"].values()}
    overall_status = (
        "failed"
        if "failed" in statuses
        else "complete"
        if statuses == {"success"}
        else "complete_with_skips"
    )
    _write_json(
        output / "status.json",
        {
            "status": overall_status,
            "mode": "private_compatible_ablation",
            "folds": int(folds_count),
            "horizons": list(ABLATION_HORIZONS),
            "models": list(requested_models),
            "feature_set": feature_set,
            "stress": use_stress_features,
        },
    )
    return summary
