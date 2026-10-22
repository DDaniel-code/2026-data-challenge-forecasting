from __future__ import annotations

from sklearn.base import BaseEstimator, RegressorMixin


class CatBoostPanelRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.04,
        thread_count: int = 4,
        random_seed: int = 42,
        verbose: bool = False,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.thread_count = thread_count
        self.random_seed = random_seed
        self.verbose = verbose

    def fit(self, X, y):
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError("CatBoost is optional; install with pip install -e '.[gbdt]'") from exc
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            thread_count=self.thread_count,
            random_seed=self.random_seed,
            verbose=self.verbose,
            task_type="CPU",
            allow_writing_files=False,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)
