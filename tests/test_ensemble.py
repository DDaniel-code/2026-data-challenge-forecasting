import numpy as np
import pandas as pd

from local_forecast.ensemble import crossfit_blend, optimize_simplex_weights
from local_forecast.models.structural import combine_components


def test_simplex_weights_and_crossfit_coverage():
    rng = np.random.default_rng(2)
    rows = []
    for horizon in (1, 6):
        for fold in range(3):
            for _ in range(12):
                truth = rng.normal()
                rows.append(
                    {
                        "forecast_step": horizon,
                        "fold": fold,
                        "target": truth,
                        "a": truth + rng.normal(scale=0.1),
                        "b": truth + rng.normal(scale=0.4),
                    }
                )
    frame = pd.DataFrame(rows)
    blended, weight_log = crossfit_blend(frame, prediction_cols=("a", "b"), target_col="target")
    assert np.isfinite(blended).all()
    for per_fold in weight_log.values():
        for weights in per_fold.values():
            assert np.all(np.asarray(weights) >= 0)
            assert np.isclose(sum(weights), 1.0)
    direct = optimize_simplex_weights(frame[["a", "b"]], frame["target"])
    assert np.isclose(direct.sum(), 1.0)


def test_generic_component_combiner():
    result = combine_components({"a": np.array([1.0]), "b": np.array([2.0])}, {"a": 0.5, "b": 2.0}, bias=-10, lower_bound=0)
    np.testing.assert_array_equal(result, [0.0])

