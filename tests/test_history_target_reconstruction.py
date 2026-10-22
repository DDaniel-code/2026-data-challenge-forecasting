from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from local_forecast.config import load_run_config
from local_forecast.features import (
    build_history_features,
    build_trajectory_frame,
    neural_history_feature_count,
    reconstruct_historical_target,
    reconstructed_history_channels,
)
from local_forecast.features.reconstructed_target import RECONSTRUCTED_HISTORY_PREFIX
from local_forecast.indexing import assert_entity_disjoint, make_entity_folds
from local_forecast.models.gru import build_gru
from local_forecast.models.tcn import build_tcn
from local_forecast.preflight import run_preflight
from local_forecast.schema import ForecastSchema, HistoryTargetReconstruction
from local_forecast.synthetic import (
    SYNTHETIC_RECONSTRUCTION_SCHEMA,
    generate_synthetic_panel,
    generate_synthetic_reconstruction_pair,
)
from local_forecast.training.trainer import make_neural_arrays, make_neural_inputs
from local_forecast.workflows import fit_model_bundle, predict_model_bundle


def test_reconstruction_schema_yaml_round_trip(tmp_path):
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    path = tmp_path / "synthetic_reconstruction_schema.yaml"
    path.write_text(yaml.safe_dump(schema.to_dict(), sort_keys=False), encoding="utf-8")
    loaded = ForecastSchema.from_yaml(path)
    assert loaded == schema
    assert schema.target_col in loaded.required_columns
    assert schema.target_col not in loaded.inference_required_columns


def test_reconstruction_components_cannot_be_known_future_inputs():
    with pytest.raises(ValueError, match="must not be known-future inputs"):
        ForecastSchema(
            entity_col="entity",
            time_col="time",
            known_future_cols=("future_input",),
            observed_history_cols=("history_input",),
            target_col="label",
            history_target_reconstruction=HistoryTargetReconstruction(
                enabled=True,
                component_cols=("future_input",),
                weights=(1.0,),
            ),
        )


def test_target_and_precomputed_lags_may_be_absent_from_inference():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    train, inference = generate_synthetic_reconstruction_pair()
    assert schema.target_col not in inference
    assert not any(column.startswith("target_lag") for column in inference)

    report = run_preflight(train, inference, schema, load_run_config("configs/base.example.yaml"))
    assert report["status"] == "PASS"
    role_check = next(check for check in report["checks"] if check["name"] == "column_role_contract")
    assert schema.target_col in role_check["details"]["training_only_labels"]
    assert schema.target_col not in role_check["details"]["required_raw_inference_columns"]


def test_train_and_inference_reconstruction_match_and_ignore_future_components():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    panel = generate_synthetic_panel(n_entities=3, seed=701)
    inference = panel.drop(columns=[schema.target_col, *schema.stratify_cols]).copy()
    future_mask = inference.groupby(schema.entity_col, sort=False).cumcount() >= 72
    inference.loc[
        future_mask,
        list(schema.history_target_reconstruction.component_cols),
    ] = np.nan

    train_design = build_trajectory_frame(panel, schema, include_target=False)
    inference_design = build_trajectory_frame(inference, schema, include_target=False)
    pd.testing.assert_frame_equal(train_design, inference_design, check_exact=True)

    changed = panel.drop(columns=[schema.target_col, *schema.stratify_cols]).copy()
    changed.loc[
        future_mask,
        list(schema.history_target_reconstruction.component_cols),
    ] = 9_999_999.0
    changed_design = build_trajectory_frame(changed, schema, include_target=False)
    pd.testing.assert_frame_equal(train_design, changed_design, check_exact=True)


def test_supervised_target_never_changes_reconstructed_history_features():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    panel = generate_synthetic_panel(n_entities=3, seed=702)
    baseline = build_trajectory_frame(panel, schema, include_target=False)
    changed = panel.copy()
    changed[schema.target_col] = np.random.default_rng(703).normal(size=len(changed))
    actual = build_trajectory_frame(changed, schema, include_target=False)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)


def test_reconstructed_lags_are_pre_cutoff_shifts_with_explicit_startup_masks():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    panel = generate_synthetic_panel(n_entities=2, seed=704)
    entity = panel[schema.entity_col].iloc[0]
    history = panel.loc[panel[schema.entity_col] == entity].iloc[:72]
    values = reconstruct_historical_target(history, schema)
    channels, names = reconstructed_history_channels(history, schema)

    expected = history[list(schema.history_target_reconstruction.component_cols)].to_numpy(float)
    expected = expected @ np.asarray(schema.history_target_reconstruction.weights)
    expected += schema.history_target_reconstruction.bias
    expected = np.maximum(expected, schema.history_target_reconstruction.lower_bound)
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(channels[:, names.index(RECONSTRUCTED_HISTORY_PREFIX)], values)

    for lag in schema.history_target_reconstruction.lags:
        lag_name = f"{RECONSTRUCTED_HISTORY_PREFIX}__lag_{lag}"
        mask_name = f"{lag_name}__missing"
        lag_values = channels[:, names.index(lag_name)]
        missing = channels[:, names.index(mask_name)]
        np.testing.assert_array_equal(lag_values[:lag], np.zeros(lag))
        np.testing.assert_array_equal(missing[:lag], np.ones(lag))
        np.testing.assert_array_equal(lag_values[lag:], values[:-lag])
        np.testing.assert_array_equal(missing[lag:], np.zeros(len(values) - lag))

    tabular = build_history_features(panel, schema)
    entity_row = tabular.loc[tabular[schema.entity_col] == entity].iloc[0]
    for lag in schema.history_target_reconstruction.lags:
        assert entity_row[f"{RECONSTRUCTED_HISTORY_PREFIX}__lag_{lag}"] == values[-1 - lag]


def test_neural_inputs_support_target_free_inference_and_decoder_is_known_future_only():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    panel = generate_synthetic_panel(n_entities=3, seed=705)
    history, future, target = make_neural_arrays(panel, schema)
    changed = panel.copy()
    changed[schema.target_col] += 123_456.0
    changed_history, changed_future, changed_target = make_neural_arrays(changed, schema)
    np.testing.assert_array_equal(history, changed_history)
    np.testing.assert_array_equal(future, changed_future)
    assert not np.array_equal(target, changed_target)

    inference = panel.drop(columns=[schema.target_col, *schema.stratify_cols]).copy()
    future_mask = inference.groupby(schema.entity_col, sort=False).cumcount() >= 72
    inference.loc[
        future_mask,
        list(schema.history_target_reconstruction.component_cols),
    ] = 8_888_888.0
    inference_history, inference_future = make_neural_inputs(inference, schema)
    np.testing.assert_array_equal(history, inference_history)
    np.testing.assert_array_equal(future, inference_future)
    assert history.shape[-1] == neural_history_feature_count(schema)
    assert future.shape[-1] == len(schema.known_future_cols)


def test_reconstruction_schema_preserves_entity_disjoint_folds():
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    panel = generate_synthetic_panel(n_entities=12, seed=706)
    folds = make_entity_folds(
        panel,
        schema.entity_col,
        3,
        stratify_cols=schema.stratify_cols,
        seed=11,
    )
    for fold in range(3):
        train_entities = folds.loc[folds["fold"] != fold, schema.entity_col]
        valid_entities = folds.loc[folds["fold"] == fold, schema.entity_col]
        assert_entity_disjoint(train_entities, valid_entities)


def test_reconstruction_gbdt_predicts_target_free_inference():
    pytest.importorskip("lightgbm")
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    train, inference = generate_synthetic_reconstruction_pair(
        n_train_entities=6,
        n_inference_entities=2,
        train_seed=707,
        inference_seed=708,
    )
    config = load_run_config("configs/base.example.yaml")
    bundle = fit_model_bundle(train, schema, config, model_name="lightgbm", smoke=True)
    predictions = predict_model_bundle(inference, bundle)
    assert len(predictions) == 2 * 144
    assert np.isfinite(predictions["prediction"]).all()
    assert schema.target_col not in predictions


@pytest.mark.parametrize("builder", [build_tcn, build_gru], ids=["tcn", "gru"])
def test_reconstruction_neural_models_predict_target_free_inference(builder):
    torch = pytest.importorskip("torch")
    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    _, inference = generate_synthetic_reconstruction_pair(
        n_train_entities=4,
        n_inference_entities=2,
        train_seed=709,
        inference_seed=710,
    )
    history, future = make_neural_inputs(inference, schema)
    model = builder(history_features=history.shape[-1], future_features=future.shape[-1], hidden_dim=8)
    prediction = model(
        torch.as_tensor(history, dtype=torch.float32),
        torch.as_tensor(future, dtype=torch.float32),
    )
    assert tuple(prediction.shape) == (2, 144)
    assert torch.isfinite(prediction).all()
