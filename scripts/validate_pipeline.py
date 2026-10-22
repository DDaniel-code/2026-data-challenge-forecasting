#!/usr/bin/env python3
from __future__ import annotations

import numpy as np
import pandas as pd

from local_forecast.features import build_trajectory_frame
from local_forecast.indexing import make_entity_folds
from local_forecast.synthetic import SYNTHETIC_SCHEMA, generate_synthetic_panel
from local_forecast.validate import validate_panel


def feature_only(frame):
    built = build_trajectory_frame(
        frame,
        SYNTHETIC_SCHEMA,
        thresholds=(0.2, 0.6),
        interactions=(("forcing", "temperature"),),
        include_target=False,
    )
    return built.drop(columns=[SYNTHETIC_SCHEMA.entity_col, SYNTHETIC_SCHEMA.time_col])


def main() -> None:
    frame = generate_synthetic_panel(n_entities=12, seed=42)
    summary = validate_panel(frame, SYNTHETIC_SCHEMA)
    original = feature_only(frame)
    future_changed = frame.copy()
    row_number = future_changed.groupby(SYNTHETIC_SCHEMA.entity_col).cumcount()
    future_changed.loc[row_number >= 72, list(SYNTHETIC_SCHEMA.observed_history_cols)] = 99_999_999.0
    pd.testing.assert_frame_equal(original, feature_only(future_changed), check_exact=True)
    targets_changed = frame.copy()
    rng = np.random.default_rng(9)
    targets_changed[SYNTHETIC_SCHEMA.target_col] = rng.normal(size=len(targets_changed))
    pd.testing.assert_frame_equal(original, feature_only(targets_changed), check_exact=True)
    folds = make_entity_folds(frame, "entity_id", 3, stratify_cols=("group",), seed=42)
    assert folds["fold"].nunique() == 3
    print(
        "stage=validate_pipeline status=success "
        f"entities={summary['entities']} features={original.shape[1]} leakage_checks=passed"
    )


if __name__ == "__main__":
    main()

