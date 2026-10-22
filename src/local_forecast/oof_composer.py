from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .locking import canonical_json_sha256, file_sha256
from .locked_decisions import (
    horizon_keys,
    normalize_feature_hashes,
    normalize_feature_set_map,
    normalize_formulation_map,
)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required {label} artifact was not found")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def parse_input_runs(entries: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for raw_entry in entries:
        label, separator, raw_path = raw_entry.partition("=")
        label = label.strip()
        raw_path = raw_path.strip()
        if not separator or not label or not raw_path:
            raise ValueError("input runs must use RUN_ID=/path/to/final_oof")
        if label in result:
            raise ValueError(f"duplicate input run id {label!r}")
        result[label] = Path(raw_path).expanduser()
    if not result:
        raise ValueError("at least one --input-run is required")
    return result


def load_source_map(path: str | Path) -> dict[str, dict[str, dict[str, str]]]:
    source = Path(path)
    if not source.is_file():
        raise ValueError("source-map file was not found")
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "models" in raw:
        raw = raw["models"]
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("source map must define a non-empty models mapping")
    result: dict[str, dict[str, dict[str, str]]] = {}
    for model_name, raw_horizons in raw.items():
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("source-map model names must be non-empty strings")
        if not isinstance(raw_horizons, Mapping):
            raise ValueError(f"source map for {model_name!r} must be a mapping")
        result[model_name] = {}
        for horizon_key, raw_entry in raw_horizons.items():
            if not isinstance(raw_entry, Mapping):
                raise ValueError(f"source-map entry {model_name}.{horizon_key} must be a mapping")
            entry = {
                "run": str(raw_entry.get("run", "")),
                "feature_set": str(raw_entry.get("feature_set", "")),
                "formulation": str(raw_entry.get("formulation", "")),
            }
            if not all(entry.values()):
                raise ValueError(
                    f"source-map entry {model_name}.{horizon_key} requires "
                    "run, feature_set, and formulation"
                )
            result[model_name][str(horizon_key)] = entry
    return result


def _load_run(run_id: str, directory: Path) -> dict[str, Any]:
    status_path = directory / "status.json"
    status = _read_json(status_path, f"status for input run {run_id!r}")
    if (
        status.get("status") != "complete"
        or status.get("mode") != "final_oof"
        or status.get("folds") != 5
    ):
        raise ValueError(f"input run {run_id!r} is not a completed locked 5-fold OOF run")
    models = status.get("selected_models")
    horizons = status.get("horizons")
    if not isinstance(models, list) or not models:
        raise ValueError(f"input run {run_id!r} is missing selected models")
    if not isinstance(horizons, list) or not horizons:
        raise ValueError(f"input run {run_id!r} is missing horizons")
    normalized_horizons = [int(value) for value in horizons]
    feature_sets = normalize_feature_set_map(
        status.get("feature_set_map"),
        selected_models=models,
        horizons=normalized_horizons,
    )
    formulations = normalize_formulation_map(
        status.get("formulation_map"),
        selected_models=models,
        horizons=normalized_horizons,
    )
    fold_lock = _read_json(directory / "fold_lock.json", f"fold lock for {run_id!r}")
    fold_hash = fold_lock.get("sha256")
    if not fold_hash or status.get("fold_sha256") != fold_hash:
        raise ValueError(f"input run {run_id!r} has inconsistent fold provenance")
    folds_path = directory / "folds.csv"
    if not folds_path.is_file() or file_sha256(folds_path) != fold_hash:
        raise ValueError(f"input run {run_id!r} fold file does not match its lock")
    resolved_config = _read_json(
        directory / "resolved_config.json", f"resolved config for {run_id!r}"
    )
    schema_snapshot = _read_json(
        directory / "schema_snapshot.json", f"schema snapshot for {run_id!r}"
    )
    config_hash = canonical_json_sha256(resolved_config)
    schema_hash = canonical_json_sha256(schema_snapshot)
    if status.get("config_sha256") != config_hash:
        raise ValueError(f"input run {run_id!r} has inconsistent config provenance")
    if status.get("schema_sha256") != schema_hash:
        raise ValueError(f"input run {run_id!r} has inconsistent schema provenance")
    if int(status.get("seed")) != int(fold_lock.get("seed")):
        raise ValueError(f"input run {run_id!r} has inconsistent seed provenance")
    task_layout = status.get("task_layout")
    if not isinstance(task_layout, Mapping):
        raise ValueError(f"input run {run_id!r} is missing task layout")
    return {
        "run_id": run_id,
        "directory": directory,
        "status_path": status_path,
        "status": status,
        "selected_models": models,
        "horizons": normalized_horizons,
        "feature_set_map": feature_sets,
        "formulation_map": formulations,
        "fold_lock": fold_lock,
        "fold_sha256": fold_hash,
        "config_sha256": config_hash,
        "schema_sha256": schema_hash,
        "resolved_config": resolved_config,
        "schema_snapshot": schema_snapshot,
        "task_layout": dict(task_layout),
    }


def _assert_common_contract(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    first = next(iter(runs.values()))
    fields = (
        "fold_sha256",
        "config_sha256",
        "schema_sha256",
        "horizons",
        "task_layout",
    )
    for run_id, run in runs.items():
        for field in fields:
            if run[field] != first[field]:
                raise ValueError(f"input run {run_id!r} has mismatched {field}")
        if int(run["status"]["seed"]) != int(first["status"]["seed"]):
            raise ValueError(f"input run {run_id!r} has mismatched seed")
    return dict(first)


def _validate_source_map(
    source_map: Mapping[str, Mapping[str, Mapping[str, str]]],
    *,
    runs: Mapping[str, Mapping[str, Any]],
    horizons: Sequence[int],
) -> None:
    expected_keys = set(horizon_keys(horizons))
    for model_name, model_map in source_map.items():
        if set(model_map) != expected_keys:
            raise ValueError(
                f"source map for {model_name!r} must specify exactly {sorted(expected_keys)}"
            )
        for horizon_key, entry in model_map.items():
            run_id = entry["run"]
            if run_id not in runs:
                raise ValueError(f"source-map run {run_id!r} was not supplied")
            run = runs[run_id]
            if model_name not in run["selected_models"]:
                raise ValueError(
                    f"input run {run_id!r} does not contain model {model_name!r}"
                )
            feature_set = entry["feature_set"]
            formulation = entry["formulation"]
            if run["feature_set_map"][model_name][horizon_key] != feature_set:
                raise ValueError("source-map feature set does not match the selected input run")
            if run["formulation_map"][model_name][horizon_key] != formulation:
                raise ValueError("source-map formulation does not match the selected input run")


def validate_composed_coverage(
    frame: pd.DataFrame,
    *,
    entity_col: str,
    time_col: str,
    horizons: Sequence[int],
    task_layout: Mapping[str, Any],
    entity_count: int,
) -> None:
    keys = [entity_col, time_col, "forecast_step"]
    if frame.duplicated(keys).any():
        raise ValueError("composed OOF contains duplicate prediction cells")
    counts = task_layout.get("valid_rows_per_horizon")
    if not isinstance(counts, Mapping):
        raise ValueError("task layout is missing valid per-horizon row counts")
    expected_counts = {
        int(horizon): entity_count * int(counts[f"h{int(horizon)}"])
        for horizon in horizons
    }
    if frame[entity_col].nunique() != entity_count:
        raise ValueError("composed OOF entity coverage is incomplete")
    actual_counts = frame.groupby("forecast_step", sort=False).size().to_dict()
    if actual_counts != expected_counts:
        raise ValueError("composed OOF valid-tail coverage is incomplete")
    if len(frame) != sum(expected_counts.values()):
        raise ValueError("composed OOF row coverage is incomplete")
    per_entity = frame.groupby([entity_col, "forecast_step"], sort=False).size()
    for horizon in horizons:
        horizon_counts = per_entity.xs(int(horizon), level="forecast_step")
        if len(horizon_counts) != entity_count or not (
            horizon_counts == int(counts[f"h{int(horizon)}"])
        ).all():
            raise ValueError("composed OOF per-entity coverage is incomplete")
    if not np.isfinite(frame[["target", "prediction"]].to_numpy(dtype=float)).all():
        raise ValueError("composed OOF contains non-finite targets or predictions")


def compose_locked_oof(
    input_runs: Mapping[str, str | Path],
    source_map: Mapping[str, Mapping[str, Mapping[str, str]]],
    output_dir: str | Path,
) -> dict[str, Any]:
    runs = {
        run_id: _load_run(run_id, Path(directory))
        for run_id, directory in input_runs.items()
    }
    common = _assert_common_contract(runs)
    horizons = common["horizons"]
    _validate_source_map(source_map, runs=runs, horizons=horizons)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)

    schema_snapshot = common["schema_snapshot"]
    entity_col = schema_snapshot.get("entity_col")
    time_col = schema_snapshot.get("time_col")
    if not isinstance(entity_col, str) or not isinstance(time_col, str):
        raise ValueError("schema snapshot is missing entity/time columns")
    folds = pd.read_csv(next(iter(runs.values()))["directory"] / "folds.csv")
    if entity_col not in folds or "fold" not in folds or folds[entity_col].duplicated().any():
        raise ValueError("locked fold table is invalid")
    entity_count = int(len(folds))
    selected_models = list(source_map)
    feature_set_map: dict[str, dict[str, str]] = {}
    formulation_map: dict[str, dict[str, str]] = {}
    canonical_source_map: dict[str, dict[str, dict[str, Any]]] = {}
    reference_keys: pd.DataFrame | None = None

    for model_name in selected_models:
        pieces: list[pd.DataFrame] = []
        feature_hashes: dict[str, str] = {}
        model_parameter_hashes: set[str] = set()
        model_parameter_manifest: Any = None
        canonical_source_map[model_name] = {}
        feature_set_map[model_name] = {}
        formulation_map[model_name] = {}
        for horizon in horizons:
            horizon_key = f"h{int(horizon)}"
            requested = dict(source_map[model_name][horizon_key])
            run = runs[requested["run"]]
            oof_path = run["directory"] / f"FINAL_{model_name}_oof.csv"
            if not oof_path.is_file():
                raise ValueError(f"selected source OOF was not found for {model_name}.{horizon_key}")
            metadata = _read_json(
                run["directory"] / "sources" / model_name / "metadata.json",
                f"source metadata for {model_name!r}",
            )
            hashes = normalize_feature_hashes(
                metadata.get("feature_sha256"), horizons=horizons
            )
            parameter_hash = metadata.get("model_parameter_sha256")
            if not isinstance(parameter_hash, str) or not parameter_hash:
                raise ValueError("selected source is missing model parameter provenance")
            model_parameter_hashes.add(parameter_hash)
            if model_parameter_manifest is None:
                model_parameter_manifest = metadata.get("model_parameter_manifest")
            frame = pd.read_csv(oof_path)
            required_columns = {
                entity_col,
                time_col,
                "_target_timestamp",
                "forecast_step",
                "fold",
                "target",
                "prediction",
            }
            missing = sorted(required_columns - set(frame))
            if missing:
                raise ValueError(f"selected source OOF is missing columns: {missing}")
            piece = frame.loc[frame["forecast_step"] == int(horizon)].copy()
            if piece.empty:
                raise ValueError(f"selected source OOF is missing {horizon_key}")
            if "formulation" in piece and not (
                piece["formulation"] == requested["formulation"]
            ).all():
                raise ValueError("selected source OOF formulation provenance is inconsistent")
            if "feature_set" in piece and not (
                piece["feature_set"] == requested["feature_set"]
            ).all():
                raise ValueError("selected source OOF feature-set provenance is inconsistent")
            expected_folds = piece[entity_col].map(folds.set_index(entity_col)["fold"])
            if expected_folds.isna().any() or not np.array_equal(
                expected_folds.to_numpy(), piece["fold"].to_numpy()
            ):
                raise ValueError("selected source OOF fold assignments are inconsistent")
            piece["formulation"] = requested["formulation"]
            piece["source_oof"] = (
                "shared_trajectory_oof.csv"
                if requested["formulation"] == "S"
                else "horizon_specific_oof.csv"
            )
            piece["feature_set"] = requested["feature_set"]
            piece["source_run"] = requested["run"]
            piece["source_directory"] = str(run["directory"])
            pieces.append(piece)
            feature_hashes[horizon_key] = hashes[horizon_key]
            feature_set_map[model_name][horizon_key] = requested["feature_set"]
            formulation_map[model_name][horizon_key] = requested["formulation"]
            canonical_source_map[model_name][horizon_key] = {
                **requested,
                "source_directory": str(run["directory"]),
                "source_status_sha256": file_sha256(run["status_path"]),
                "source_oof_sha256": file_sha256(oof_path),
                "feature_sha256": hashes[horizon_key],
                "model_parameter_sha256": parameter_hash,
            }
        if len(model_parameter_hashes) != 1:
            raise ValueError(f"selected sources for {model_name!r} use different model parameters")
        composed = pd.concat(pieces, ignore_index=True).sort_values(
            [entity_col, time_col, "forecast_step"], kind="stable"
        ).reset_index(drop=True)
        validate_composed_coverage(
            composed,
            entity_col=entity_col,
            time_col=time_col,
            horizons=horizons,
            task_layout=common["task_layout"],
            entity_count=entity_count,
        )
        keys = [entity_col, time_col, "_target_timestamp", "forecast_step", "fold", "target"]
        if reference_keys is None:
            reference_keys = composed[keys].copy()
        else:
            pd.testing.assert_frame_equal(
                reference_keys,
                composed[keys],
                check_dtype=False,
                check_exact=True,
            )
        composed_path = output / f"FINAL_{model_name}_oof.csv"
        composed.to_csv(composed_path, index=False)
        _write_json(
            output / "sources" / model_name / "metadata.json",
            {
                "model": model_name,
                "feature_set_map": feature_set_map[model_name],
                "formulation_map": formulation_map[model_name],
                "source_map": canonical_source_map[model_name],
                "feature_sha256": feature_hashes,
                "fold_sha256": common["fold_sha256"],
                "config_sha256": common["config_sha256"],
                "schema_sha256": common["schema_sha256"],
                "seed": int(common["status"]["seed"]),
                "folds": 5,
                "horizons": horizons,
                "task_layout": common["task_layout"],
                "model_parameter_manifest": model_parameter_manifest,
                "model_parameter_sha256": next(iter(model_parameter_hashes)),
                "composed_oof": composed_path.name,
                "provenance_validated": True,
            },
        )

    first_directory = next(iter(runs.values()))["directory"]
    for filename in ("folds.csv", "fold_lock.json", "resolved_config.json", "schema_snapshot.json"):
        shutil.copy2(first_directory / filename, output / filename)
    status = {
        "status": "complete",
        "mode": "final_oof",
        "composition_mode": "per_model_per_horizon_sources",
        "folds": 5,
        "selected_models": selected_models,
        "horizons": horizons,
        "seed": int(common["status"]["seed"]),
        "config_sha256": common["config_sha256"],
        "schema_sha256": common["schema_sha256"],
        "fold_sha256": common["fold_sha256"],
        "task_layout": common["task_layout"],
        "feature_set_map": feature_set_map,
        "formulation_map": formulation_map,
        "source_map": canonical_source_map,
        "input_runs": {
            run_id: {
                "directory": str(run["directory"]),
                "status_sha256": file_sha256(run["status_path"]),
            }
            for run_id, run in runs.items()
        },
    }
    _write_json(output / "status.json", status)
    return status
