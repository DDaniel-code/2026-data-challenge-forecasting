from __future__ import annotations

from sklearn.base import BaseEstimator, RegressorMixin


class LightGBMPanelRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.04,
        num_leaves: int = 31,
        n_jobs: int = 4,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError("LightGBM is optional; install with pip install -e '.[gbdt]'") from exc
        self.model_ = LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            device_type="cpu",
            verbosity=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)
