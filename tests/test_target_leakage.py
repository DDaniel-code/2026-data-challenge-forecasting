import numpy as np
import pandas as pd
from dataclasses import replace

from local_forecast.features import build_trajectory_frame
from local_forecast.training.trainer import make_neural_arrays


def test_target_changes_do_not_change_tabular_features(panel, schema):
    baseline = build_trajectory_frame(panel, schema, include_target=False)
    changed = panel.copy()
    changed[schema.target_col] = np.random.default_rng(444).normal(size=len(changed))
    for col in schema.component_cols:
        changed[col] = np.random.default_rng(555).normal(size=len(changed))
    actual = build_trajectory_frame(changed, schema, include_target=False)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)


def test_neural_decoder_inputs_ignore_targets_and_future_observed(panel, schema):
    history, future, _ = make_neural_arrays(panel, schema)
    changed = panel.copy()
    rows = changed.groupby(schema.entity_col).cumcount()
    changed.loc[rows >= 72, list(schema.observed_history_cols)] = 99_999_999.0
    changed[schema.target_col] = -123456.0
    changed_history, changed_future, _ = make_neural_arrays(changed, schema)
    np.testing.assert_array_equal(history, changed_history)
    np.testing.assert_array_equal(future, changed_future)


def _schema_with_historical_target(schema):
    return replace(
        schema,
        observed_history_cols=(*schema.observed_history_cols, schema.target_col),
    )


def test_post_cutoff_target_changes_do_not_change_features_when_target_is_historical_input(panel, schema):
    historical_target_schema = _schema_with_historical_target(schema)
    baseline = build_trajectory_frame(panel, historical_target_schema, include_target=False)
    changed = panel.copy()
    future_rows = changed.groupby(schema.entity_col).cumcount() >= 72
    changed.loc[future_rows, schema.target_col] = np.random.default_rng(91).normal(
        size=int(future_rows.sum())
    )
    actual = build_trajectory_frame(changed, historical_target_schema, include_target=False)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)


def test_pre_cutoff_target_changes_may_change_explicit_historical_features(panel, schema):
    historical_target_schema = _schema_with_historical_target(schema)
    baseline = build_trajectory_frame(panel, historical_target_schema, include_target=False)
    changed = panel.copy()
    history_rows = changed.groupby(schema.entity_col).cumcount() < 72
    changed.loc[history_rows, schema.target_col] += 10.0
    actual = build_trajectory_frame(changed, historical_target_schema, include_target=False)
    target_history_columns = [
        column for column in baseline if column.startswith(f"hist__{schema.target_col}__")
    ]
    assert target_history_columns
    assert not baseline[target_history_columns].equals(actual[target_history_columns])
    non_target_history_columns = [
        column for column in baseline if not column.startswith(f"hist__{schema.target_col}__")
    ]
    pd.testing.assert_frame_equal(
        baseline[non_target_history_columns],
        actual[non_target_history_columns],
        check_exact=True,
    )


def test_raw_or_future_target_never_enters_tabular_inputs(panel, schema):
    historical_target_schema = _schema_with_historical_target(schema)
    design = build_trajectory_frame(panel, historical_target_schema, include_target=False)
    assert schema.target_col not in design.columns
    assert not any(column.startswith(f"future__{schema.target_col}__") for column in design.columns)
    assert any(column.startswith(f"hist__{schema.target_col}__") for column in design.columns)


def test_neural_future_decoder_inputs_exclude_target_when_target_is_historical_input(panel, schema):
    historical_target_schema = _schema_with_historical_target(schema)
    history, future, _ = make_neural_arrays(panel, historical_target_schema)
    assert history.shape[-1] == len(historical_target_schema.observed_history_cols)
    assert future.shape[-1] == len(historical_target_schema.known_future_cols)
    changed = panel.copy()
    future_rows = changed.groupby(schema.entity_col).cumcount() >= 72
    changed.loc[future_rows, schema.target_col] = 99_999_999.0
    changed_history, changed_future, _ = make_neural_arrays(changed, historical_target_schema)
    np.testing.assert_array_equal(history, changed_history)
    np.testing.assert_array_equal(future, changed_future)
