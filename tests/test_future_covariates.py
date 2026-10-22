import pandas as pd

from local_forecast.features.future_covariates import build_future_covariate_features


def test_known_future_change_affects_features(panel, schema):
    baseline = build_future_covariate_features(
        panel, schema, thresholds=(0.2,), interactions=(("forcing", "temperature"),)
    )
    changed = panel.copy()
    rows = changed.groupby(schema.entity_col).cumcount()
    changed.loc[rows >= 72, "forcing"] += 10.0
    actual = build_future_covariate_features(
        changed, schema, thresholds=(0.2,), interactions=(("forcing", "temperature"),)
    )
    assert not baseline.equals(actual)
    assert {"future__direction__sin", "future__direction__cos"}.issubset(baseline.columns)


def test_future_feature_generation_is_deterministic(panel, schema):
    first = build_future_covariate_features(panel, schema, rolling_windows=(3, 6))
    second = build_future_covariate_features(panel, schema, rolling_windows=(3, 6))
    pd.testing.assert_frame_equal(first, second, check_exact=True)

