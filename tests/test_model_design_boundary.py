from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from local_forecast.config import load_run_config
from local_forecast.features import TARGET_TIME_COL
from local_forecast.indexing import make_entity_folds
from local_forecast.model_design import (
    is_model_feature_name,
    split_model_inputs,
)
from local_forecast.preflight import run_preflight
from local_forecast.synthetic import SYNTHETIC_LAG_SCHEMA, generate_synthetic_panel
from local_forecast.training.oof import run_oof
from local_forecast.workflows import build_design


def _panels():
    schema = SYNTHETIC_LAG_SCHEMA
    train = generate_synthetic_panel(n_entities=8, seed=1001)
    inference = generate_synthetic_panel(n_entities=3, seed=1002)
    inference[schema.entity_col] = "inference_" + inference[schema.entity_col]
    future = inference.groupby(schema.entity_col, sort=False).cumcount() >= 72
    inference.loc[future, list(schema.observed_history_cols)] = np.nan
    inference = inference.drop(
        columns=[schema.target_col, *schema.component_cols, *schema.stratify_cols]
    )
    return train, inference


def test_internal_metadata_is_separate_from_train_and_inference_matrices():
    schema = SYNTHETIC_LAG_SCHEMA
    config = load_run_config("configs/base.example.yaml")
    train, inference = _panels()
    train_working = build_design(train, schema, config, include_target=True)
    inference_working = build_design(inference, schema, config, include_target=False)
    train_inputs = split_model_inputs(train_working, schema, include_target=True)
    inference_inputs = split_model_inputs(
        inference_working,
        schema,
        feature_columns=train_inputs.X.columns,
    )

    for working, inputs in (
        (train_working, train_inputs),
        (inference_working, inference_inputs),
    ):
        assert {schema.entity_col, schema.time_col}.issubset(working.columns)
        assert {schema.entity_col, schema.time_col}.issubset(inputs.metadata.columns)
        assert schema.entity_col not in inputs.X
        assert schema.time_col not in inputs.X
        assert all(is_model_feature_name(column) for column in inputs.X)
    assert list(train_inputs.X.columns) == list(inference_inputs.X.columns)


def test_identifiers_are_valid_internal_metadata_even_when_listed_as_prohibited_raw_columns():
    base = SYNTHETIC_LAG_SCHEMA
    schema = replace(
        base,
        prohibited_feature_cols=(base.entity_col, base.time_col, "raw_forbidden"),
    )
    train, inference = _panels()
    train["raw_forbidden"] = 123.0
    inference["raw_forbidden"] = -456.0
    report = run_preflight(train, inference, schema, load_run_config("configs/base.example.yaml"))
    assert report["status"] == "PASS"
    assert any(
        check["name"] == "internal_working_metadata" and check["status"] == "PASS"
        for check in report["checks"]
    )
    transform = next(check for check in report["checks"] if check["name"] == "inference_transform")
    assert transform["status"] == "PASS"
    assert transform["details"]["metadata_columns_retained_separately"] == [
        schema.entity_col,
        schema.time_col,
        "forecast_step",
        TARGET_TIME_COL,
    ]


def test_explicit_identifier_feature_request_is_rejected():
    schema = SYNTHETIC_LAG_SCHEMA
    train, _ = _panels()
    working = build_design(
        train,
        schema,
        load_run_config("configs/base.example.yaml"),
        include_target=True,
    )
    with pytest.raises(ValueError, match="not generated/allowlisted"):
        split_model_inputs(
            working,
            schema,
            feature_columns=["forecast_step", schema.entity_col, schema.time_col],
            include_target=True,
        )


class ColumnGuardRegressor(RegressorMixin, BaseEstimator):
    observed_columns: list[tuple[str, ...]] = []

    def fit(self, X, y):
        columns = tuple(X.columns)
        assert columns
        assert all(is_model_feature_name(column) for column in columns)
        assert "raw_forbidden" not in columns
        self.__class__.observed_columns.append(columns)
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        assert all(is_model_feature_name(column) for column in X.columns)
        assert "raw_forbidden" not in X.columns
        return np.full(len(X), self.mean_)


def test_no_raw_or_prohibited_column_reaches_oof_estimators():
    schema = SYNTHETIC_LAG_SCHEMA
    train, _ = _panels()
    working = build_design(
        train,
        schema,
        load_run_config("configs/base.example.yaml"),
        include_target=True,
    )
    working["raw_forbidden"] = np.arange(len(working), dtype=float)
    model_inputs = split_model_inputs(working, schema, include_target=True)
    folds = make_entity_folds(
        train,
        schema.entity_col,
        3,
        stratify_cols=schema.stratify_cols,
        seed=12,
    )
    ColumnGuardRegressor.observed_columns.clear()
    result = run_oof(
        working,
        folds,
        ColumnGuardRegressor(),
        entity_col=schema.entity_col,
        target_col=schema.target_col,
        feature_cols=model_inputs.X.columns,
    )
    assert len(ColumnGuardRegressor.observed_columns) == 3
    assert np.isfinite(result["prediction"]).all()
