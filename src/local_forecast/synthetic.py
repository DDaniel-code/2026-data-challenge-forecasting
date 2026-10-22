from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .schema import ForecastSchema, HistoryLagDerivation, HistoryTargetReconstruction


SYNTHETIC_SCHEMA = ForecastSchema(
    entity_col="entity_id",
    time_col="hour",
    known_future_cols=("forcing", "temperature", "direction"),
    observed_history_cols=("response", "auxiliary"),
    target_col="target",
    component_cols=("component_a", "component_b"),
    stratify_cols=("group",),
    directional_periods={"direction": 360.0},
)


SYNTHETIC_RECONSTRUCTION_SCHEMA = ForecastSchema(
    entity_col="entity_id",
    time_col="hour",
    known_future_cols=("forcing", "temperature", "direction"),
    observed_history_cols=("response", "auxiliary"),
    target_col="target",
    component_cols=(),
    stratify_cols=("group",),
    directional_periods={"direction": 360.0},
    history_target_reconstruction=HistoryTargetReconstruction(
        enabled=True,
        component_cols=("component_a", "component_b"),
        weights=(0.37, 1.11),
        bias=0.05,
        lower_bound=0.0,
        lags=(1, 3, 6, 24, 48),
    ),
)


SYNTHETIC_LAG_SCHEMA = replace(
    SYNTHETIC_SCHEMA,
    history_lag_derivations=(
        HistoryLagDerivation(
            source_col="response",
            lags=(1, 3, 6, 24, 48),
            add_missing_indicators=True,
        ),
    ),
)


SYNTHETIC_RECONSTRUCTION_LAG_SCHEMA = replace(
    SYNTHETIC_RECONSTRUCTION_SCHEMA,
    history_lag_derivations=(
        HistoryLagDerivation(
            source_col="response",
            lags=(1, 3, 6, 24, 48),
            add_missing_indicators=True,
        ),
    ),
)


def generate_synthetic_panel(
    *,
    n_entities: int = 20,
    history_length: int = 72,
    forecast_length: int = 144,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a nonlinear panel solely for infrastructure testing."""
    if n_entities < 2 or history_length < 4 or forecast_length < 2:
        raise ValueError("synthetic dimensions are too small")
    rng = np.random.default_rng(seed)
    total = history_length + forecast_length
    frames: list[pd.DataFrame] = []
    hours = np.arange(1, total + 1)
    for entity in range(n_entities):
        vulnerability = rng.uniform(0.65, 1.55)
        phase = rng.uniform(0, 2 * np.pi)
        wave1 = np.exp(-0.5 * ((hours - rng.uniform(45, 85)) / rng.uniform(8, 15)) ** 2)
        wave2 = 0.85 * np.exp(-0.5 * ((hours - rng.uniform(125, 175)) / rng.uniform(12, 24)) ** 2)
        forcing = np.maximum(0, wave1 + wave2 + 0.08 * rng.normal(size=total))
        temperature = 0.45 + 0.25 * np.sin(2 * np.pi * hours / 24 + phase)
        temperature += 0.04 * rng.normal(size=total)
        direction = np.mod(180 + 125 * np.sin(2 * np.pi * hours / 36 + phase), 360)

        response = np.zeros(total)
        auxiliary = np.zeros(total)
        for t in range(total):
            prior = response[t - 1] if t else rng.uniform(0.02, 0.08)
            threshold = max(forcing[t] - 0.28, 0) ** 1.35
            response[t] = max(
                0,
                0.87 * prior
                + vulnerability * (0.24 * threshold + 0.035 * forcing[t])
                - 0.025 * max(temperature[t] - 0.55, 0)
                + rng.normal(0, 0.012),
            )
            auxiliary[t] = max(0, 0.72 * (auxiliary[t - 1] if t else 0) + 0.18 * forcing[t])
        component_a = vulnerability * (0.55 * response + 0.18 * np.square(forcing))
        component_b = 0.35 * auxiliary + 0.08 * np.maximum(temperature - 0.5, 0)
        target = np.maximum(0, component_a + component_b + rng.normal(0, 0.015, total))
        frames.append(
            pd.DataFrame(
                {
                    "entity_id": f"synthetic_{entity:03d}",
                    "hour": hours,
                    "forcing": forcing,
                    "temperature": temperature,
                    "direction": direction,
                    "response": response,
                    "auxiliary": auxiliary,
                    "target": target,
                    "component_a": component_a,
                    "component_b": component_b,
                    "group": f"g{entity % 3}",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def generate_synthetic_reconstruction_pair(
    *,
    n_train_entities: int = 8,
    n_inference_entities: int = 3,
    history_length: int = 72,
    forecast_length: int = 144,
    train_seed: int = 42,
    inference_seed: int = 314,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a target-bearing train panel and a target-free inference panel."""
    train = generate_synthetic_panel(
        n_entities=n_train_entities,
        history_length=history_length,
        forecast_length=forecast_length,
        seed=train_seed,
    )
    inference = generate_synthetic_panel(
        n_entities=n_inference_entities,
        history_length=history_length,
        forecast_length=forecast_length,
        seed=inference_seed,
    )
    inference[SYNTHETIC_RECONSTRUCTION_SCHEMA.entity_col] = (
        "inference_" + inference[SYNTHETIC_RECONSTRUCTION_SCHEMA.entity_col]
    )
    row_number = inference.groupby(
        SYNTHETIC_RECONSTRUCTION_SCHEMA.entity_col, sort=False
    ).cumcount()
    future_mask = row_number >= history_length
    inference.loc[
        future_mask,
        list(SYNTHETIC_RECONSTRUCTION_SCHEMA.observed_history_cols),
    ] = np.nan
    inference.loc[
        future_mask,
        list(SYNTHETIC_RECONSTRUCTION_SCHEMA.history_target_reconstruction.component_cols),
    ] = np.nan
    inference = inference.drop(
        columns=[
            SYNTHETIC_RECONSTRUCTION_SCHEMA.target_col,
            *SYNTHETIC_RECONSTRUCTION_SCHEMA.stratify_cols,
        ]
    )
    return train, inference
