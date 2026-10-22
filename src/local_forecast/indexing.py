from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def make_entity_folds(
    frame: pd.DataFrame,
    entity_col: str,
    n_splits: int,
    *,
    stratify_cols: Sequence[str] = (),
    seed: int = 42,
) -> pd.DataFrame:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    cols = [entity_col, *stratify_cols]
    entities = frame[cols].drop_duplicates()
    if entities[entity_col].duplicated().any():
        raise ValueError("stratification columns must be constant within each entity")
    if len(entities) < n_splits:
        raise ValueError("number of entities must be at least n_splits")
    if stratify_cols:
        labels = entities[list(stratify_cols)].astype(str).agg("|".join, axis=1)
    else:
        labels = pd.Series("all", index=entities.index)
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[int]] = defaultdict(list)
    for pos, label in enumerate(labels):
        buckets[str(label)].append(pos)
    fold = np.full(len(entities), -1, dtype=int)
    offset = 0
    for label in sorted(buckets):
        positions = np.asarray(buckets[label], dtype=int)
        rng.shuffle(positions)
        for j, pos in enumerate(positions):
            fold[pos] = (offset + j) % n_splits
        offset = (offset + len(positions)) % n_splits
    result = entities[[entity_col]].copy().reset_index(drop=True)
    result["fold"] = fold
    if set(result["fold"]) != set(range(n_splits)):
        # Extremely fragmented strata can starve folds; rebalance deterministically.
        order = rng.permutation(len(result))
        result.loc[order, "fold"] = np.arange(len(result)) % n_splits
    return result.sort_values(entity_col, kind="stable").reset_index(drop=True)


def assert_entity_disjoint(train_entities: Iterable, valid_entities: Iterable) -> None:
    overlap = set(train_entities).intersection(valid_entities)
    if overlap:
        raise AssertionError(f"entity leakage detected for {len(overlap)} entities")


def trajectory_horizon_indices(horizons: Sequence[int], forecast_length: int) -> np.ndarray:
    values = np.asarray(horizons, dtype=int)
    if np.any(values < 1) or np.any(values > forecast_length):
        raise ValueError("horizons must be within 1..forecast_length")
    return values - 1

