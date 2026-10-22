"""Immutable lower-bound clipping for a completed wide production submission."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd


PREDICTION_COLUMNS = ("prediction_h1", "prediction_h6", "prediction_h24", "prediction_h48")
COMPETITION_PREDICTION_COLUMNS = (
    "osi_target_t01h",
    "osi_target_t06h",
    "osi_target_t24h",
    "osi_target_t48h",
)
COMPETITION_KEYS = ("fipsCode", "timestamp_et")
HORIZONS = (1, 6, 24, 48)
EXPECTED_ROWS = 9_072
EXPECTED_VALID_CELLS = 31_311
POLICY = "current locked ensemble -> lower-bound clip at 0"


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prohibited(path: Path) -> bool:
    parts = [part.lower() for part in path.resolve().parts]
    return (
        "dataset" in parts
        or ("artifacts" in parts and "private" in parts)
        or ("data" in parts and "private" in parts)
        or any("locked" in part for part in parts)
    )


def _read_explicit_csv(
    path: str | Path, label: str, *, allow_private_source: bool = False
) -> tuple[Path, pd.DataFrame]:
    resolved = Path(path).resolve()
    if _prohibited(resolved) and not allow_private_source:
        raise ValueError(f"clipper refuses prohibited {label} paths")
    if not resolved.is_file():
        raise ValueError(f"{label} must name one existing regular file")
    return resolved, pd.read_csv(resolved)


def _validate_prediction_frame(frame: pd.DataFrame, prediction_columns: tuple[str, ...]) -> None:
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"submission must contain exactly {EXPECTED_ROWS} rows")
    missing = sorted(set(prediction_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"submission lacks required horizon columns: {missing}")
    entity_count, remainder = divmod(EXPECTED_ROWS, 144)
    if remainder:
        raise AssertionError("fixed submission row contract is not divisible by 144 origins")
    total_valid = 0
    for horizon, column in zip(HORIZONS, prediction_columns, strict=True):
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        valid = ~np.isnan(values)
        if not np.isfinite(values[valid]).all():
            raise ValueError(f"submission contains non-finite valid predictions in {column}")
        expected = entity_count * (144 - horizon)
        if int(valid.sum()) != expected:
            raise ValueError(f"submission valid-cell coverage is incorrect for {column}")
        total_valid += int(valid.sum())
    if total_valid != EXPECTED_VALID_CELLS:
        raise ValueError(f"submission must contain exactly {EXPECTED_VALID_CELLS} valid prediction cells")


def _resolve_submission_contract(source: pd.DataFrame, sample: pd.DataFrame) -> dict[str, Any]:
    """Validate the generic or competition-wide schema without changing source row ordering."""
    _validate_prediction_frame(source, PREDICTION_COLUMNS)
    if list(source.columns) == list(sample.columns):
        identifiers = [column for column in source.columns if column not in PREDICTION_COLUMNS]
        if not source.loc[:, identifiers].equals(sample.loc[:, identifiers]):
            raise ValueError("source row order or identifier values differ from sample submission")
        return {
            "mode": "matching_schema",
            "output_prediction_columns": PREDICTION_COLUMNS,
            "source_prediction_columns": PREDICTION_COLUMNS,
        }
    if not set(COMPETITION_KEYS).issubset(source.columns) or not set(COMPETITION_KEYS).issubset(sample.columns):
        raise ValueError("source and sample-submission schemas differ without a supported key mapping")
    missing_sample_predictions = sorted(set(COMPETITION_PREDICTION_COLUMNS) - set(sample.columns))
    if missing_sample_predictions:
        raise ValueError(f"sample submission lacks required competition prediction columns: {missing_sample_predictions}")
    if not source.loc[:, COMPETITION_KEYS].equals(sample.loc[:, COMPETITION_KEYS]):
        raise ValueError("source row order or (fipsCode, timestamp_et) identifiers differ from sample submission")
    return {
        "mode": "generic_to_competition_schema",
        "output_prediction_columns": COMPETITION_PREDICTION_COLUMNS,
        "source_prediction_columns": PREDICTION_COLUMNS,
    }


def clip_final_predictions(
    *,
    source_path: str | Path,
    sample_submission_path: str | Path,
    output_dir: str | Path,
    allow_private_source: bool = False,
) -> dict[str, Any]:
    """Write a new clipped submission and manifest without modifying the source artifact."""
    source_file, source = _read_explicit_csv(
        source_path, "source", allow_private_source=allow_private_source
    )
    _, sample = _read_explicit_csv(sample_submission_path, "sample-submission")
    destination = Path(output_dir).resolve()
    if _prohibited(destination):
        raise ValueError("clipper refuses prohibited output paths")
    contract = _resolve_submission_contract(source, sample)
    destination.mkdir(parents=True, exist_ok=True)
    output_file = destination / "final_predictions_clipped.csv"
    manifest_file = destination / "freeze_manifest.json"
    existing = [path.name for path in (output_file, manifest_file) if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite immutable final artifact files: {existing}")

    clipped = source.copy()
    clipped_counts: dict[str, int] = {}
    source_masks: dict[str, np.ndarray] = {}
    for horizon, column in zip(HORIZONS, contract["source_prediction_columns"], strict=True):
        before = pd.to_numeric(source[column], errors="raise").to_numpy(dtype=float)
        valid = ~np.isnan(before)
        after = np.maximum(before[valid], 0.0)
        clipped_counts[f"h{horizon}"] = int((before[valid] < 0).sum())
        clipped.loc[valid, column] = after
        source_masks[column] = np.isnan(before)

    if contract["mode"] == "matching_schema":
        final_output = clipped
    else:
        final_output = sample.copy()
        for source_column, output_column in zip(
            contract["source_prediction_columns"], contract["output_prediction_columns"], strict=True
        ):
            final_output[output_column] = clipped[source_column].to_numpy()
    _validate_prediction_frame(final_output, contract["output_prediction_columns"])
    if list(final_output.columns) != list(sample.columns):
        raise AssertionError("final output no longer conforms to the sample-submission schema")
    for source_column, output_column in zip(
        contract["source_prediction_columns"], contract["output_prediction_columns"], strict=True
    ):
        before = pd.to_numeric(source[source_column], errors="raise").to_numpy(dtype=float)
        after = pd.to_numeric(final_output[output_column], errors="raise").to_numpy(dtype=float)
        valid = ~source_masks[source_column]
        if not np.array_equal(np.isnan(after), source_masks[source_column]):
            raise AssertionError("clip operation changed the invalid-tail NaN mask")
        if not np.array_equal(before[valid & (before >= 0)], after[valid & (before >= 0)]):
            raise AssertionError("clip operation changed a nonnegative valid prediction")
        if np.any(after[valid] < 0):
            raise AssertionError("clip operation left a negative valid prediction")
        changed = valid & (before != after)
        if np.any(before[changed] >= 0):
            raise AssertionError("only negative valid predictions may change")
    if contract["mode"] == "matching_schema":
        identifiers = [column for column in source.columns if column not in PREDICTION_COLUMNS]
        if not source.loc[:, identifiers].equals(final_output.loc[:, identifiers]):
            raise AssertionError("clip operation changed source row order or identifiers")
    elif not source.loc[:, COMPETITION_KEYS].equals(final_output.loc[:, COMPETITION_KEYS]):
        raise AssertionError("clip operation changed source row order or identifiers")

    final_output.to_csv(output_file, index=False)
    manifest = {
        "policy": POLICY,
        "source_prediction_filename": source_file.name,
        "source_prediction_sha256": _sha256(source_file),
        "final_output_filename": output_file.name,
        "final_output_sha256": _sha256(output_file),
        "clipped_cells": {"total": int(sum(clipped_counts.values())), "by_horizon": clipped_counts},
        "row_count": int(len(final_output)),
        "valid_prediction_cells": EXPECTED_VALID_CELLS,
        "nan_mask_validation": {
            "identical": True,
            "nan_cells": int(sum(mask.sum() for mask in source_masks.values())),
        },
        "schema_validation": "PASS",
        "schema_mode": contract["mode"],
        "prediction_column_mapping": dict(
            zip(contract["source_prediction_columns"], contract["output_prediction_columns"], strict=True)
        ),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
