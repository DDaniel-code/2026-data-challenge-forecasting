from __future__ import annotations

from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

from .baseline import ConstantRegressor, LastValueRegressor
from .catboost_model import CatBoostPanelRegressor
from .extra_trees import ExtraTreesPanelRegressor
from .hurdle import HurdleRegressor
from .lightgbm_model import LightGBMPanelRegressor
from .ridge import RidgePanelRegressor


SUPPORTED_MODEL_NAMES = (
    "zero",
    "persistence",
    "ridge",
    "extra_trees",
    "lightgbm",
    "catboost",
    "hurdle",
)


def make_model(
    name: str,
    *,
    seed: int = 42,
    threads: int = 4,
    smoke: bool = False,
    persistence_feature: str | None = None,
):
    threads = min(max(int(threads), 1), 6)
    if name == "zero":
        return ConstantRegressor(0.0)
    if name == "persistence":
        if not persistence_feature:
            raise ValueError("persistence model requires a last-value feature name")
        return LastValueRegressor(persistence_feature)
    if name == "ridge":
        return RidgePanelRegressor(alpha=5.0)
    if name == "extra_trees":
        return ExtraTreesPanelRegressor(
            n_estimators=40 if smoke else 180,
            max_depth=8 if smoke else 12,
            min_samples_leaf=2,
            n_jobs=threads,
            random_state=seed,
        )
    if name == "lightgbm":
        return LightGBMPanelRegressor(
            n_estimators=40 if smoke else 300,
            learning_rate=0.08 if smoke else 0.04,
            num_leaves=15 if smoke else 31,
            n_jobs=threads,
            random_state=seed,
        )
    if name == "catboost":
        return CatBoostPanelRegressor(
            iterations=40 if smoke else 300,
            depth=4 if smoke else 6,
            learning_rate=0.08 if smoke else 0.04,
            thread_count=threads,
            random_seed=seed,
            verbose=False,
        )
    if name == "hurdle":
        return HurdleRegressor(
            threshold=0.0,
            classifier=RandomForestClassifier(
                n_estimators=30 if smoke else 100,
                max_depth=6,
                n_jobs=threads,
                random_state=seed,
            ),
            regressor=ExtraTreesRegressor(
                n_estimators=40 if smoke else 160,
                max_depth=10,
                min_samples_leaf=2,
                n_jobs=threads,
                random_state=seed,
            ),
        )
    raise ValueError(f"unsupported model {name!r}; choose from {SUPPORTED_MODEL_NAMES}")

