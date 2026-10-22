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

from local_forecast.config import load_run_config
from local_forecast.features import build_history_features
from local_forecast.models.gru import build_gru
from local_forecast.models.tcn import build_tcn
from local_forecast.preflight import run_preflight
from local_forecast.synthetic import (
    SYNTHETIC_RECONSTRUCTION_SCHEMA,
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
        description="Synthetic-only target-reconstruction train/inference smoke workflow"
    )
    parser.add_argument("--config", default="configs/base.example.yaml")
    parser.add_argument(
        "--output-dir",
        default="artifacts/synthetic/history_target_reconstruction",
    )
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    schema = SYNTHETIC_RECONSTRUCTION_SCHEMA
    config = load_run_config(args.config)
    train, inference = generate_synthetic_reconstruction_pair(
        n_train_entities=8,
        n_inference_entities=3,
    )
    preflight = run_preflight(train, inference, schema, config)
    if preflight["status"] != "PASS":
        raise RuntimeError("synthetic reconstruction preflight failed")

    canonical_history = build_history_features(
        train,
        schema,
        history_length=int(config["history_length"]),
    )
    bundle = fit_model_bundle(train, schema, config, model_name="lightgbm", smoke=True)
    gbdt_predictions = predict_model_bundle(inference, bundle)
    if not np.isfinite(gbdt_predictions["prediction"]).all():
        raise RuntimeError("non-finite synthetic GBDT predictions")
    gbdt_predictions.to_csv(output / "lightgbm_predictions.csv", index=False)

    entity_ids = train[schema.entity_col].drop_duplicates().tolist()
    train_ids, valid_ids = set(entity_ids[:-2]), set(entity_ids[-2:])
    train_arrays = make_neural_arrays(
        train.loc[train[schema.entity_col].isin(train_ids)],
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )
    valid_arrays = make_neural_arrays(
        train.loc[train[schema.entity_col].isin(valid_ids)],
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )
    inference_history, inference_future = make_neural_inputs(
        inference,
        schema,
        history_length=int(config["history_length"]),
        forecast_length=int(config["forecast_length"]),
    )

    import torch

    device = select_device()
    deep_status = {}
    for name, builder in (("tcn", build_tcn), ("gru", build_gru)):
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
            raise RuntimeError(f"unexpected {name} inference shape: {prediction.shape}")
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"non-finite {name} inference predictions")
        deep_status[name] = {
            "status": "PASS",
            "device": metrics["device"],
            "prediction_shape": list(prediction.shape),
        }

    report = {
        "status": "PASS",
        "synthetic_only": True,
        "private_data_accessed": False,
        "preflight": preflight["status"],
        "canonical_history_rows": int(len(canonical_history)),
        "inference_target_absent": schema.target_col not in inference,
        "precomputed_target_lags_absent": not any(
            column.startswith("target_lag") for column in inference
        ),
        "lightgbm_prediction_rows": int(len(gbdt_predictions)),
        "deep_models": deep_status,
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
