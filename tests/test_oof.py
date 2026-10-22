import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from local_forecast.features import build_trajectory_frame
from local_forecast.indexing import make_entity_folds
import local_forecast.training.oof as oof_module
from local_forecast.training.oof import run_oof


class MeanRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_every_oof_prediction_comes_from_unseen_entity(panel, schema, monkeypatch):
    design = build_trajectory_frame(panel, schema)
    folds = make_entity_folds(panel, "entity_id", 3, stratify_cols=("group",), seed=17)
    checked = []

    def record_disjoint(train_entities, valid_entities):
        assert set(train_entities).isdisjoint(valid_entities)
        checked.append((len(train_entities), len(valid_entities)))

    monkeypatch.setattr(oof_module, "assert_entity_disjoint", record_disjoint)
    oof = run_oof(
        design,
        folds,
        MeanRegressor(),
        entity_col="entity_id",
        target_col="target",
        feature_cols=["forecast_step"],
    )
    assert len(checked) == 3
    assert len(oof) == len(design)
    assert np.isfinite(oof["prediction"]).all()
    assert oof.groupby("entity_id")["fold"].nunique().eq(1).all()
