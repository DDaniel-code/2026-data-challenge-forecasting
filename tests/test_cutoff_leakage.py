import pandas as pd

from local_forecast.features import build_trajectory_frame


def test_post_cutoff_observed_changes_do_not_change_features(panel, schema):
    baseline = build_trajectory_frame(panel, schema, include_target=False)
    changed = panel.copy()
    row_index = changed.groupby(schema.entity_col).cumcount()
    changed.loc[row_index >= 72, list(schema.observed_history_cols)] = 99_999_999.0
    actual = build_trajectory_frame(changed, schema, include_target=False)
    pd.testing.assert_frame_equal(baseline, actual, check_exact=True)

