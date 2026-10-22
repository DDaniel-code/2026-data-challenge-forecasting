from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from local_forecast.config import load_run_config
from local_forecast.features import build_trajectory_frame, derive_history_lag_frame
from local_forecast.ordering import ORIGINAL_ROW_ORDER_COL, canonicalize_panel
from local_forecast.preflight import run_preflight
from local_forecast.schema import ForecastSchema
from local_forecast.synthetic import (
    SYNTHETIC_LAG_SCHEMA,
    generate_synthetic_panel,
)
from local_forecast.validate import validate_panel
from local_forecast.workflows import (
    fit_model_bundle,
    numeric_feature_columns,
    predict_model_bundle,
)


def _train_and_target_free_inference():
    schema = SYNTHETIC_LAG_SCHEMA
    train = generate_synthetic_panel(n_entities=7, seed=801)
    inference = generate_synthetic_panel(n_entities=3, seed=802)
    inference[schema.entity_col] = "inference_" + inference[schema.entity_col]
    ordered = canonicalize_panel(inference, schema)
    future_mask = ordered.groupby(schema.entity_col, sort=False).cumcount() >= 72
    future_keys = ordered.loc[future_mask, [schema.entity_col, schema.time_col]]
    inference = inference.merge(
        future_keys.assign(_future=True),
        on=[schema.entity_col, schema.time_col],
        how="left",
    )
    inference.loc[inference["_future"].eq(True), list(schema.observed_history_cols)] = np.nan
    inference = inference.drop(
        columns=[schema.target_col, *schema.component_cols, *schema.stratify_cols, "_future"]
    )
    return train, inference


def _sort_by_keys(frame, schema):
    return frame.sort_values([schema.entity_col, schema.time_col], kind="stable").reset_index(drop=True)


def test_history_lag_schema_yaml_round_trip(tmp_path):
    schema = SYNTHETIC_LAG_SCHEMA
    path = tmp_path / "history_lags.yaml"
    path.write_text(yaml.safe_dump(schema.to_dict(), sort_keys=False), encoding="utf-8")
    assert ForecastSchema.from_yaml(path) == schema


def test_shuffled_rows_produce_identical_features_and_predictions():
    schema = SYNTHETIC_LAG_SCHEMA
    panel = generate_synthetic_panel(n_entities=5, seed=803)
    shuffled = panel.sample(frac=1.0, random_state=804).reset_index(drop=True)
    baseline = build_trajectory_frame(panel, schema, include_target=True)
    actual = build_trajectory_frame(shuffled, schema, include_target=True)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)

    train, inference = _train_and_target_free_inference()
    config = load_run_config("configs/base.example.yaml")
    bundle = fit_model_bundle(train, schema, config, model_name="ridge", smoke=True)
    baseline_prediction = predict_model_bundle(inference, bundle)
    shuffled_inference = inference.sample(frac=1.0, random_state=805).reset_index(drop=True)
    shuffled_prediction = predict_model_bundle(shuffled_inference, bundle)
    pd.testing.assert_frame_equal(
        _sort_by_keys(baseline_prediction, schema),
        _sort_by_keys(shuffled_prediction, schema),
        check_exact=True,
    )


def test_inference_predictions_restore_relative_source_order():
    schema = SYNTHETIC_LAG_SCHEMA
    train, inference = _train_and_target_free_inference()
    inference = inference.sample(frac=1.0, random_state=806).reset_index(drop=True)
    config = load_run_config("configs/base.example.yaml")
    bundle = fit_model_bundle(train, schema, config, model_name="ridge", smoke=True)
    predictions = predict_model_bundle(inference, bundle)

    ordered = canonicalize_panel(inference, schema)
    future = ordered.groupby(schema.entity_col, sort=False).tail(144)
    expected = future.sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")[[
        schema.entity_col,
        schema.time_col,
    ]].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        predictions[[schema.entity_col, schema.time_col]],
        expected,
        check_exact=True,
    )


def test_grouped_lags_never_cross_entity_boundaries_and_record_startup_gaps():
    schema = SYNTHETIC_LAG_SCHEMA
    panel = generate_synthetic_panel(n_entities=3, seed=807)
    entity_codes = {entity: index for index, entity in enumerate(sorted(panel[schema.entity_col].unique()))}
    panel["response"] = panel[schema.entity_col].map(entity_codes) * 10_000 + panel[schema.time_col]
    shuffled = panel.sample(frac=1.0, random_state=808).reset_index(drop=True)
    derived, names = derive_history_lag_frame(shuffled, schema)
    lag_name = "derived__hist_lag__response__lag_1"
    missing_name = f"{lag_name}__missing"
    assert lag_name in names and missing_name in names

    for entity, group in derived.groupby(schema.entity_col, sort=False):
        assert group.iloc[0][lag_name] == 0.0
        assert group.iloc[0][missing_name] == 1.0
        expected_first = entity_codes[entity] * 10_000 + 1
        assert group.iloc[1][lag_name] == expected_first
        assert group.iloc[1][missing_name] == 0.0


def test_startup_lag_missingness_is_structural_and_base_missingness_still_fails():
    schema = SYNTHETIC_LAG_SCHEMA
    panel = generate_synthetic_panel(n_entities=3, seed=809)
    facts = validate_panel(panel, schema)
    assert facts["derived_history_lag_variables"]
    derived, names = derive_history_lag_frame(panel, schema)
    assert np.isfinite(derived[names].to_numpy()).all()
    assert any(name.endswith("__missing") for name in names)

    broken = panel.copy()
    broken.loc[0, schema.history_lag_derivations[0].source_col] = np.nan
    try:
        validate_panel(broken, schema)
    except ValueError as exc:
        assert "observed-history inputs contain missing" in str(exc)
    else:
        raise AssertionError("missing required base history value was accepted")


def test_future_values_precomputed_lags_and_extra_columns_cannot_change_features():
    schema = SYNTHETIC_LAG_SCHEMA
    panel = generate_synthetic_panel(n_entities=4, seed=810)
    baseline = build_trajectory_frame(panel, schema, include_target=False)
    changed = panel.copy()
    future_mask = canonicalize_panel(changed, schema).groupby(schema.entity_col, sort=False).cumcount() >= 72
    # The generated panel is canonical, so this positional mask addresses the same future rows.
    changed.loc[future_mask.to_numpy(), "response"] = 7_777_777.0
    changed["response_lag_1"] = np.random.default_rng(811).normal(size=len(changed))
    changed["unused_numeric"] = np.random.default_rng(812).normal(size=len(changed))
    actual = build_trajectory_frame(changed, schema, include_target=False)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)


def test_extra_columns_are_warned_ignored_and_numeric_identifiers_are_excluded():
    schema = SYNTHETIC_LAG_SCHEMA
    train, inference = _train_and_target_free_inference()
    train["training_only_extra"] = 1_234_567.0
    train["precomputed_response_lag_1"] = train.groupby(schema.entity_col, sort=False)[
        "response"
    ].shift(1)
    inference["precomputed_response_lag_1"] = inference.groupby(
        schema.entity_col, sort=False
    )["response"].shift(1)
    report = run_preflight(train, inference, schema, load_run_config("configs/base.example.yaml"))
    assert report["status"] == "PASS"
    unexpected = next(check for check in report["checks"] if check["name"] == "unexpected_columns")
    assert unexpected["status"] == "WARN"

    numeric_ids = train.copy()
    numeric_ids[schema.entity_col] = numeric_ids[schema.entity_col].str.extract(r"(\d+)")[0].astype(int)
    design = build_trajectory_frame(numeric_ids, schema, include_target=True)
    features = numeric_feature_columns(design, schema)
    assert schema.entity_col not in features
    assert schema.time_col not in features
    assert all(
        feature == "forecast_step"
        or feature.startswith(("hist__", "derived__", "future__"))
        for feature in features
    )


def test_preflight_rejects_duplicate_or_unparseable_times():
    schema = SYNTHETIC_LAG_SCHEMA
    train, inference = _train_and_target_free_inference()
    config = load_run_config("configs/base.example.yaml")

    duplicate = train.copy()
    first_entity = duplicate[schema.entity_col].iloc[0]
    entity_rows = duplicate.index[duplicate[schema.entity_col] == first_entity]
    duplicate.loc[entity_rows[1], schema.time_col] = duplicate.loc[entity_rows[0], schema.time_col]
    duplicate_report = run_preflight(duplicate, inference, schema, config)
    assert duplicate_report["status"] == "FAIL"
    assert any(
        check["name"] == "training_panel_contract"
        and "must be unique" in check["message"]
        for check in duplicate_report["checks"]
    )

    invalid = train.copy()
    invalid[schema.time_col] = invalid[schema.time_col].astype(object)
    invalid.loc[invalid.index[0], schema.time_col] = "not-a-time"
    invalid_report = run_preflight(invalid, inference, schema, config)
    assert invalid_report["status"] == "FAIL"
    assert any(
        check["name"] == "training_panel_contract"
        and "unparseable" in check["message"]
        for check in invalid_report["checks"]
    )
