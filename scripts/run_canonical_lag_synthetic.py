#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd

from local_forecast.config import load_run_config
from local_forecast.features import build_trajectory_frame, derive_history_lag_frame
from local_forecast.models.gru import build_gru
from local_forecast.models.tcn import build_tcn
from local_forecast.ordering import ORIGINAL_ROW_ORDER_COL, canonicalize_panel
from local_forecast.preflight import run_preflight
from local_forecast.synthetic import (
    SYNTHETIC_RECONSTRUCTION_LAG_SCHEMA,
    generate_synthetic_reconstruction_pair,
)
from local_forecast.training.trainer import (
    make_neural_arrays,
    make_neural_inputs,
    train_torch_trajectory,
)
from local_forecast.utils.device import select_device
from local_forecast.workflows import fit_model_bundle, predict_model_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic-only canonical ordering and derived-history-lag validation"
    )
    parser.add_argument("--config", default="configs/base.example.yaml")
    parser.add_argument(
        "--output-dir",
        default="artifacts/synthetic/canonical_history_lags",
    )
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    schema = SYNTHETIC_RECONSTRUCTION_LAG_SCHEMA
    config = load_run_config(args.config)
    train, inference = generate_synthetic_reconstruction_pair(
        n_train_entities=8,
        n_inference_entities=3,
        train_seed=901,
        inference_seed=902,
    )
    shuffled_train = train.sample(frac=1.0, random_state=903).reset_index(drop=True)
    shuffled_inference = inference.sample(frac=1.0, random_state=904).reset_index(drop=True)

    preflight = run_preflight(shuffled_train, shuffled_inference, schema, config)
    if preflight["status"] != "PASS":
        raise RuntimeError("shuffled synthetic preflight failed")
    source_order_statuses = {
        check["name"]: check["status"]
        for check in preflight["checks"]
        if check["name"] in {"training_source_order", "inference_source_order"}
    }
    if set(source_order_statuses.values()) != {"WARN"}:
        raise RuntimeError("shuffled panels did not produce source-order warnings")

    canonical_design = build_trajectory_frame(train, schema, include_target=True)
    shuffled_design = build_trajectory_frame(shuffled_train, schema, include_target=True)
    pd.testing.assert_frame_equal(canonical_design, shuffled_design, check_exact=True)
    lag_frame, lag_names = derive_history_lag_frame(shuffled_train, schema)
    if not lag_names or not np.isfinite(lag_frame[lag_names].to_numpy()).all():
        raise RuntimeError("derived historical lag features are missing or non-finite")

    model_status = {}
    for model_name in ("lightgbm", "catboost"):
        bundle = fit_model_bundle(
            shuffled_train,
            schema,
            config,
            model_name=model_name,
            smoke=True,
        )
        predictions = predict_model_bundle(shuffled_inference, bundle)
        if not np.isfinite(predictions["prediction"]).all():
            raise RuntimeError(f"non-finite {model_name} predictions")
        expected_order = (
            canonicalize_panel(shuffled_inference, schema)
            .groupby(schema.entity_col, sort=False)
            .tail(int(config["forecast_length"]))
            .sort_values(ORIGINAL_ROW_ORDER_COL, kind="stable")
            [[schema.entity_col, schema.time_col]]
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            predictions[[schema.entity_col, schema.time_col]],
            expected_order,
            check_exact=True,
        )
        predictions.to_csv(output / f"{model_name}_predictions.csv", index=False)
        model_status[model_name] = {
            "status": "PASS",
            "prediction_rows": int(len(predictions)),
            "source_order_restored": True,
        }

    entity_ids = canonicalize_panel(shuffled_train, schema)[schema.entity_col].drop_duplicates().tolist()
    train_ids, valid_ids = set(entity_ids[:-2]), set(entity_ids[-2:])
    train_arrays = make_neural_arrays(
        shuffled_train.loc[shuffled_train[schema.entity_col].isin(train_ids)],
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )
    valid_arrays = make_neural_arrays(
        shuffled_train.loc[shuffled_train[schema.entity_col].isin(valid_ids)],
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )
    inference_history, inference_future = make_neural_inputs(
        shuffled_inference,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )

    import torch

    device = select_device()
    for model_name, builder in (("tcn", build_tcn), ("gru", build_gru)):
        model = builder(
            history_features=train_arrays[0].shape[-1],
            future_features=train_arrays[1].shape[-1],
            hidden_dim=12,
            dropout=0.0,
        )
        model, metrics = train_torch_trajectory(
            model,
            train_arrays,
            valid_arrays,
            epochs=1,
            patience=1,
            batch_size=min(4, len(train_arrays[0])),
            dataloader_workers=0,
            seed=int(config["seed"]),
        )
        model.eval()
        with torch.no_grad():
            prediction = model(
                torch.as_tensor(inference_history, dtype=torch.float32, device=device),
                torch.as_tensor(inference_future, dtype=torch.float32, device=device),
            ).cpu().numpy()
        if prediction.shape != (len(inference_history), int(config["forecast_length"])):
            raise RuntimeError(f"unexpected {model_name} inference shape: {prediction.shape}")
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"non-finite {model_name} inference predictions")
        model_status[model_name] = {
            "status": "PASS",
            "device": metrics["device"],
            "prediction_shape": list(prediction.shape),
        }

    report = {
        "status": "PASS",
        "synthetic_only": True,
        "private_data_accessed": False,
        "preflight": preflight["status"],
        "source_order_checks": source_order_statuses,
        "canonical_features_identical": True,
        "derived_lag_columns": len(lag_names),
        "startup_missing_masks": sum(name.endswith("__missing") for name in lag_names),
        "historical_target_reconstruction": "PASS",
        "models": model_status,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
