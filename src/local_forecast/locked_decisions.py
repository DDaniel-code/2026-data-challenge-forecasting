from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


FEATURE_SETS = {"basic", "stress"}
FORMULATIONS = {"S", "H"}


def horizon_keys(horizons: Sequence[int]) -> list[str]:
    return [f"h{int(horizon)}" for horizon in horizons]


def normalize_feature_set_map(
    raw_map: Mapping[str, Any] | None,
    *,
    selected_models: Sequence[str],
    horizons: Sequence[int],
) -> dict[str, dict[str, str]]:
    if not isinstance(raw_map, Mapping) or set(raw_map) != set(selected_models):
        raise ValueError("locked final OOF feature-set decisions are incomplete")
    keys = horizon_keys(horizons)
    normalized: dict[str, dict[str, str]] = {}
    for model_name in selected_models:
        raw_value = raw_map[model_name]
        if isinstance(raw_value, str):
            values = {key: raw_value for key in keys}
        elif isinstance(raw_value, Mapping) and set(raw_value) == set(keys):
            values = {key: str(raw_value[key]) for key in keys}
        else:
            raise ValueError(
                f"locked feature-set decisions for {model_name!r} must cover {keys}"
            )
        invalid = sorted(set(values.values()) - FEATURE_SETS)
        if invalid:
            raise ValueError(f"unsupported locked feature sets for {model_name!r}: {invalid}")
        normalized[model_name] = values
    return normalized


def normalize_formulation_map(
    raw_map: Mapping[str, Any] | None,
    *,
    selected_models: Sequence[str],
    horizons: Sequence[int],
) -> dict[str, dict[str, str]]:
    if not isinstance(raw_map, Mapping) or set(raw_map) != set(selected_models):
        raise ValueError("locked final OOF formulation decisions are incomplete")
    keys = horizon_keys(horizons)
    normalized: dict[str, dict[str, str]] = {}
    for model_name in selected_models:
        raw_value = raw_map[model_name]
        if not isinstance(raw_value, Mapping) or set(raw_value) != set(keys):
            raise ValueError(
                f"locked formulation decisions for {model_name!r} must cover {keys}"
            )
        values = {key: str(raw_value[key]) for key in keys}
        invalid = sorted(set(values.values()) - FORMULATIONS)
        if invalid:
            raise ValueError(f"unsupported locked formulations for {model_name!r}: {invalid}")
        normalized[model_name] = values
    return normalized


def normalize_source_map(
    raw_map: Mapping[str, Any] | None,
    *,
    selected_models: Sequence[str],
    horizons: Sequence[int],
    feature_set_map: Mapping[str, Mapping[str, str]],
    formulation_map: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, dict[str, Any]]]:
    keys = horizon_keys(horizons)
    if raw_map is None:
        return {
            model_name: {
                key: {
                    "feature_set": feature_set_map[model_name][key],
                    "formulation": formulation_map[model_name][key],
                }
                for key in keys
            }
            for model_name in selected_models
        }
    if not isinstance(raw_map, Mapping) or set(raw_map) != set(selected_models):
        raise ValueError("locked final OOF source map is incomplete")
    normalized: dict[str, dict[str, dict[str, Any]]] = {}
    for model_name in selected_models:
        raw_model = raw_map[model_name]
        if not isinstance(raw_model, Mapping) or set(raw_model) != set(keys):
            raise ValueError(f"locked source map for {model_name!r} must cover {keys}")
        normalized[model_name] = {}
        for key in keys:
            entry = raw_model[key]
            if not isinstance(entry, Mapping):
                raise ValueError(f"locked source-map entry {model_name}.{key} must be a mapping")
            normalized_entry = dict(entry)
            if normalized_entry.get("feature_set") != feature_set_map[model_name][key]:
                raise ValueError("locked source-map feature set is inconsistent")
            if normalized_entry.get("formulation") != formulation_map[model_name][key]:
                raise ValueError("locked source-map formulation is inconsistent")
            normalized[model_name][key] = normalized_entry
    return normalized


def normalize_feature_hashes(
    raw_hashes: Any,
    *,
    horizons: Sequence[int],
) -> dict[str, str]:
    keys = horizon_keys(horizons)
    if isinstance(raw_hashes, str) and raw_hashes:
        return {key: raw_hashes for key in keys}
    if isinstance(raw_hashes, Mapping) and set(raw_hashes) == set(keys):
        result = {key: str(raw_hashes[key]) for key in keys}
        if all(result.values()):
            return result
    raise ValueError("locked feature hash metadata is incomplete")
