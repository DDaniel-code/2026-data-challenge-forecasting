"""Explicit-path exporter for the approved OOF post-processing laboratory input."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd


HORIZON_COUNTS = {1: 34_177, 6: 32_982, 24: 28_680, 48: 22_944}
EXPECTED_ROWS = sum(HORIZON_COUNTS.values())
EXPECTED_ENTITIES = 239
REQUIRED_SOURCE_COLUMNS = (
    "_target_timestamp",
    "forecast_step",
    "fold",
    "target",
    "pred__FINAL_extra_trees",
    "pred__FINAL_lightgbm",
    "pred__FINAL_catboost",
    "ensemble_prediction",
)
CANONICAL_COLUMNS = (
    "entity_id",
    "origin_timestamp",
    "target_timestamp",
    "horizon",
    "fold_id",
    "y_true",
    "pred_et",
    "pred_lgbm",
    "pred_catboost",
    "pred_current_ensemble",
)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_prohibited_path(path: str | Path) -> bool:
    """Conservatively reject paths the local-only project rules designate confidential."""
    parts = [part.lower() for part in Path(path).resolve().parts]
    return (
        "dataset" in parts
        or ("artifacts" in parts and "private" in parts)
        or ("data" in parts and "private" in parts)
        or any("locked" in part for part in parts)
    )


def _as_utc_timestamp(values: pd.Series, name: str) -> pd.Series:
    try:
        return pd.to_datetime(values, errors="raise", utc=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain parseable timestamps") from exc


def _validate_finite(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains non-finite values")
        frame[column] = values


def validate_source_frame(frame: pd.DataFrame, *, entity_col: str, origin_col: str) -> pd.DataFrame:
    """Fail closed against the exact corrected rolling-origin OOF contract."""
    if not entity_col or not origin_col or entity_col == origin_col:
        raise ValueError("--entity-col and --origin-col must be distinct non-empty source column names")
    required = {entity_col, origin_col, *REQUIRED_SOURCE_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"source file is missing required columns: {missing}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"source must contain exactly {EXPECTED_ROWS} rows")
    canonical = pd.DataFrame(
        {
            "entity_id": frame[entity_col],
            "origin_timestamp": _as_utc_timestamp(frame[origin_col], origin_col),
            "target_timestamp": _as_utc_timestamp(frame["_target_timestamp"], "_target_timestamp"),
            "horizon": pd.to_numeric(frame["forecast_step"], errors="raise"),
            "fold_id": frame["fold"],
            "y_true": frame["target"],
            "pred_et": frame["pred__FINAL_extra_trees"],
            "pred_lgbm": frame["pred__FINAL_lightgbm"],
            "pred_catboost": frame["pred__FINAL_catboost"],
            "pred_current_ensemble": frame["ensemble_prediction"],
        }
    )
    horizon_values = canonical["horizon"].to_numpy(dtype=float)
    if not np.isfinite(horizon_values).all() or not np.equal(horizon_values, np.floor(horizon_values)).all():
        raise ValueError("forecast_step must contain finite integer horizons")
    canonical["horizon"] = horizon_values.astype(int)
    if set(canonical["horizon"].unique()) != set(HORIZON_COUNTS):
        raise ValueError("source horizons must be exactly {1, 6, 24, 48}")
    actual_horizon_counts = canonical["horizon"].value_counts().to_dict()
    if actual_horizon_counts != HORIZON_COUNTS:
        raise ValueError(f"source horizon counts do not match corrected contract: {actual_horizon_counts}")
    if canonical["entity_id"].nunique(dropna=False) != EXPECTED_ENTITIES:
        raise ValueError(f"source must contain exactly {EXPECTED_ENTITIES} unique entities")
    if canonical["fold_id"].nunique(dropna=False) != 5:
        raise ValueError("source must contain exactly five folds")
    entity_fold_counts = canonical.groupby("entity_id", dropna=False)["fold_id"].nunique(dropna=False)
    if (entity_fold_counts != 1).any():
        raise ValueError("an entity belongs to more than one fold")
    if canonical[["entity_id", "origin_timestamp", "horizon"]].duplicated().any():
        raise ValueError("source contains duplicate (entity, origin, horizon) cells")
    _validate_finite(
        canonical,
        ["y_true", "pred_et", "pred_lgbm", "pred_catboost", "pred_current_ensemble"],
    )
    if (canonical["y_true"] < 0).any():
        raise ValueError("target contains negative values")
    target_spread = canonical.groupby(["entity_id", "target_timestamp"], dropna=False)["y_true"].agg(
        lambda values: np.ptp(values.to_numpy(dtype=float))
    )
    if (target_spread > 1e-10).any():
        raise ValueError("one entity/target_timestamp has inconsistent target values")
    expected_target_time = canonical["origin_timestamp"] + pd.to_timedelta(canonical["horizon"], unit="h")
    if not canonical["target_timestamp"].equals(expected_target_time):
        raise ValueError("target_timestamp must equal origin_timestamp + horizon hours")
    return canonical.loc[:, CANONICAL_COLUMNS]


def _input_schema() -> dict[str, Any]:
    return {
        "version": 1,
        "canonical_oof_file": "canonical_oof.csv",
        "horizon_unit": "hours",
        "columns": {column: column for column in CANONICAL_COLUMNS},
        "early_window": {
            "start": "2026-03-14T00:00:00Z",
            "end": "2026-03-15T00:00:00Z",
        },
    }


def export_oof_lab_input(
    *,
    source: str | Path,
    output_dir: str | Path,
    entity_col: str,
    origin_col: str,
    allow_private_source: bool = False,
) -> dict[str, Any]:
    """Export one supplied source file; do not discover, modify, or inspect any other artifact."""
    source_path = Path(source).resolve()
    destination = Path(output_dir).resolve()
    if is_prohibited_path(source_path) and not allow_private_source:
        raise ValueError("exporter refuses prohibited or locked source paths")
    if is_prohibited_path(destination):
        raise ValueError("exporter refuses prohibited or locked output paths")
    if not source_path.is_file():
        raise ValueError("--source must name one existing regular file")
    destination.mkdir(parents=True, exist_ok=True)
    canonical_path = destination / "canonical_oof.csv"
    schema_path = destination / "input_schema.json"
    manifest_path = destination / "export_manifest.json"
    existing = [path.name for path in (canonical_path, schema_path, manifest_path) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing export files: {existing}")
    source_hash = _sha256(source_path)
    source_frame = pd.read_csv(source_path)
    canonical = validate_source_frame(source_frame, entity_col=entity_col, origin_col=origin_col)
    canonical.to_csv(canonical_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    schema_path.write_text(json.dumps(_input_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    horizon_counts = {
        f"h{horizon}": int((canonical["horizon"] == horizon).sum()) for horizon in HORIZON_COUNTS
    }
    fold_counts = {
        str(fold): int(count) for fold, count in canonical["fold_id"].value_counts().sort_index().items()
    }
    manifest = {
        "source_filename": source_path.name,
        "source_sha256": source_hash,
        "canonical_oof_sha256": _sha256(canonical_path),
        "row_count": int(len(canonical)),
        "entity_count": int(canonical["entity_id"].nunique(dropna=False)),
        "horizon_counts": horizon_counts,
        "fold_counts": fold_counts,
        "column_mapping": {
            "entity_id": entity_col,
            "origin_timestamp": origin_col,
            "target_timestamp": "_target_timestamp",
            "horizon": "forecast_step",
            "fold_id": "fold",
            "y_true": "target",
            "pred_et": "pred__FINAL_extra_trees",
            "pred_lgbm": "pred__FINAL_lightgbm",
            "pred_catboost": "pred__FINAL_catboost",
            "pred_current_ensemble": "ensemble_prediction",
        },
        "timestamp_validation": "PASS",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
