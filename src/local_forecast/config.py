from __future__ import annotations

from pathlib import Path

import yaml

from .schema import ForecastSchema


def load_run_config(path: str | Path) -> dict:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("run config must contain a mapping")
    required = {"seed", "history_length", "forecast_length", "horizons", "features", "runtime"}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"run config is missing keys: {missing}")
    history_length = int(payload["history_length"])
    forecast_length = int(payload["forecast_length"])
    horizons = tuple(int(value) for value in payload["horizons"])
    if history_length < 1 or forecast_length < 1:
        raise ValueError("history_length and forecast_length must be positive")
    if any(value < 1 or value > forecast_length for value in horizons):
        raise ValueError("every horizon must fall within the forecast trajectory")
    runtime = payload["runtime"]
    if int(runtime.get("cpu_threads", 4)) > 6:
        raise ValueError("cpu_threads must be <= 6 for the supported laptop profile")
    if int(runtime.get("heavy_jobs_parallel", 1)) != 1:
        raise ValueError("heavy_jobs_parallel must remain 1")
    if int(runtime.get("dataloader_workers", 0)) > 1:
        raise ValueError("dataloader_workers must be <= 1 on macOS")
    if int(runtime.get("neural_batch_size", 16)) > 32:
        raise ValueError("neural_batch_size must be <= 32")
    return payload


def feature_options(schema: ForecastSchema, config: dict, *, stress: bool = True) -> dict:
    feature_config = config.get("features", {})
    config_thresholds = tuple(float(value) for value in feature_config.get("thresholds", ()))
    config_interactions = tuple(tuple(pair) for pair in feature_config.get("interactions", ()))
    thresholds = tuple(schema.thresholds) or config_thresholds
    interactions = tuple(schema.interactions) or config_interactions
    return {
        "rolling_windows": tuple(int(value) for value in feature_config.get("rolling_windows", ()))
        if stress
        else (),
        "thresholds": thresholds if stress else (),
        "interactions": interactions if stress else (),
        "circular_periods": schema.directional_periods,
    }

