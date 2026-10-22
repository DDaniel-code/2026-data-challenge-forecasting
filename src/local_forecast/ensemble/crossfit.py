from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .optimize import optimize_simplex_weights


def crossfit_blend(
    oof: pd.DataFrame,
    *,
    prediction_cols: Sequence[str],
    target_col: str,
    fold_col: str = "fold",
    horizon_col: str = "forecast_step",
) -> tuple[pd.Series, dict[int, dict[int, list[float]]]]:
    """Fit weights off-fold, optionally separately for every forecast step."""
    blended = pd.Series(np.nan, index=oof.index, dtype=float)
    weight_log: dict[int, dict[int, list[float]]] = {}
    horizons = sorted(oof[horizon_col].unique()) if horizon_col in oof else [0]
    for horizon in horizons:
        horizon_mask = np.ones(len(oof), dtype=bool) if horizon == 0 else oof[horizon_col].to_numpy() == horizon
        weight_log[int(horizon)] = {}
        for fold in sorted(oof[fold_col].unique()):
            valid_mask = horizon_mask & (oof[fold_col].to_numpy() == fold)
            train_mask = horizon_mask & ~valid_mask
            if not train_mask.any() or not valid_mask.any():
                raise ValueError("cross-fit blend requires train and validation rows for every fold/horizon")
            weights = optimize_simplex_weights(
                oof.loc[train_mask, list(prediction_cols)].to_numpy(),
                oof.loc[train_mask, target_col].to_numpy(),
            )
            blended.loc[valid_mask] = oof.loc[valid_mask, list(prediction_cols)].to_numpy() @ weights
            weight_log[int(horizon)][int(fold)] = weights.tolist()
    if blended.isna().any():
        raise AssertionError("cross-fit blend did not cover all rows")
    return blended, weight_log

