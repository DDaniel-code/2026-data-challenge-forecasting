import pandas as pd

from local_forecast.features import build_trajectory_frame
from local_forecast.indexing import make_entity_folds
from local_forecast.synthetic import generate_synthetic_panel


def test_seeded_generation_features_and_folds_are_reproducible(schema):
    first = generate_synthetic_panel(n_entities=10, seed=77)
    second = generate_synthetic_panel(n_entities=10, seed=77)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    pd.testing.assert_frame_equal(
        build_trajectory_frame(first, schema), build_trajectory_frame(second, schema), check_exact=True
    )
    pd.testing.assert_frame_equal(
        make_entity_folds(first, "entity_id", 5, stratify_cols=("group",), seed=77),
        make_entity_folds(second, "entity_id", 5, stratify_cols=("group",), seed=77),
        check_exact=True,
    )

