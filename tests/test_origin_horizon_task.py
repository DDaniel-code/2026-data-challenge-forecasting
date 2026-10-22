from __future__ import annotations

import numpy as np
import pandas as pd

from local_forecast.config import load_run_config
from local_forecast.features import TARGET_TIME_COL, valid_rows_per_horizon
from local_forecast.production import format_submission_predictions
from local_forecast.synthetic import SYNTHETIC_SCHEMA, generate_synthetic_panel
from local_forecast.workflows import build_scoring_design, numeric_feature_columns


HORIZONS = (1, 6, 24, 48)
PER_ENTITY_VALID = {1: 143, 6: 138, 24: 120, 48: 96}


def test_origin_horizon_task_has_exact_valid_tail_counts_and_timestamps():
    entities = 3
    panel = generate_synthetic_panel(n_entities=entities, seed=1401)
    config = load_run_config("configs/base.example.yaml")
    design = build_scoring_design(
        panel,
        SYNTHETIC_SCHEMA,
        config,
        include_target=True,
        stress=True,
    )
    assert valid_rows_per_horizon(144, HORIZONS) == PER_ENTITY_VALID
    assert len(design) == entities * sum(PER_ENTITY_VALID.values())
    assert design.groupby("forecast_step").size().to_dict() == {
        horizon: entities * count for horizon, count in PER_ENTITY_VALID.items()
    }
    assert not design.duplicated(["entity_id", "hour", "forecast_step"]).any()
    assert (design[TARGET_TIME_COL] == design["hour"] + design["forecast_step"]).all()
    for horizon, count in PER_ENTITY_VALID.items():
        subset = design.loc[design["forecast_step"] == horizon]
        assert subset.groupby("entity_id")["hour"].nunique().eq(count).all()
        assert subset["hour"].min() == 73
        assert subset["hour"].max() == 216 - horizon

    target_lookup = panel.set_index(["entity_id", "hour"])["target"]
    mapped = pd.MultiIndex.from_frame(design[["entity_id", TARGET_TIME_COL]])
    np.testing.assert_allclose(design["target"], target_lookup.reindex(mapped).to_numpy())


def test_official_structural_counts_are_exact():
    assert {horizon: 239 * count for horizon, count in PER_ENTITY_VALID.items()} == {
        1: 34_177,
        6: 32_982,
        24: 28_680,
        48: 22_944,
    }
    assert 239 * sum(PER_ENTITY_VALID.values()) == 118_783
    assert 239 * 144 * 4 == 137_664
    assert 63 * 144 == 9_072


def test_post_history_outage_values_cannot_change_scoring_features():
    panel = generate_synthetic_panel(n_entities=3, seed=1402)
    config = load_run_config("configs/base.example.yaml")
    baseline = build_scoring_design(
        panel,
        SYNTHETIC_SCHEMA,
        config,
        include_target=False,
        stress=True,
    )
    changed = panel.copy()
    future_mask = changed.groupby("entity_id", sort=False).cumcount() >= 72
    changed.loc[future_mask, ["response", "auxiliary"]] += 1_000_000.0
    actual = build_scoring_design(
        changed,
        SYNTHETIC_SCHEMA,
        config,
        include_target=False,
        stress=True,
    )
    columns = [
        "entity_id",
        "hour",
        TARGET_TIME_COL,
        *numeric_feature_columns(baseline, SYNTHETIC_SCHEMA),
    ]
    pd.testing.assert_frame_equal(baseline[columns], actual[columns], check_exact=True)


def test_submission_format_has_every_origin_and_nan_invalid_tails():
    entities = 3
    panel = generate_synthetic_panel(n_entities=entities, seed=1403)
    panel = panel.sample(frac=1.0, random_state=1404).reset_index(drop=True)
    config = load_run_config("configs/base.example.yaml")
    design = build_scoring_design(
        panel,
        SYNTHETIC_SCHEMA,
        config,
        include_target=False,
        stress=False,
    )
    valid = design[["entity_id", "hour", TARGET_TIME_COL, "forecast_step"]].copy()
    valid["prediction"] = 0.01 * valid[TARGET_TIME_COL]
    submission = format_submission_predictions(
        valid,
        panel,
        SYNTHETIC_SCHEMA,
        history_length=72,
        forecast_length=144,
        horizons=HORIZONS,
    )
    assert len(submission) == entities * 144
    assert list(submission.columns) == [
        "entity_id",
        "hour",
        "prediction_h1",
        "prediction_h6",
        "prediction_h24",
        "prediction_h48",
    ]
    expected_origins = panel.loc[panel["hour"] >= 73, ["entity_id", "hour"]].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(submission[["entity_id", "hour"]], expected_origins)
    for horizon, count in PER_ENTITY_VALID.items():
        column = f"prediction_h{horizon}"
        assert int(submission[column].notna().sum()) == entities * count
        per_entity_tail = submission.groupby("entity_id", sort=False)[column].apply(
            lambda values: int(values.isna().sum())
        )
        assert per_entity_tail.eq(horizon).all()
