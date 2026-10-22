#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from local_forecast.config import load_run_config
from local_forecast.synthetic import SYNTHETIC_SCHEMA, generate_synthetic_panel
from local_forecast.workflows import fit_model_bundle, predict_model_bundle


def make_separated_panels():
    train = generate_synthetic_panel(n_entities=14, seed=42)
    test = generate_synthetic_panel(n_entities=5, seed=909)
    test = test.copy()
    test["entity_id"] = "inference_" + test["entity_id"].str.removeprefix("synthetic_")
    test = test.drop(columns=[SYNTHETIC_SCHEMA.target_col, *SYNTHETIC_SCHEMA.component_cols, *SYNTHETIC_SCHEMA.stratify_cols])
    rows = test.groupby(SYNTHETIC_SCHEMA.entity_col).cumcount()
    test.loc[rows >= 72, list(SYNTHETIC_SCHEMA.observed_history_cols)] = float("nan")
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic-only separated train/inference E2E check")
    parser.add_argument("--config", default="configs/base.example.yaml")
    parser.add_argument("--output-dir", default="artifacts/synthetic/separated_e2e")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = load_run_config(args.config)
    train, test = make_separated_panels()
    if set(train["entity_id"]).intersection(test["entity_id"]):
        raise AssertionError("synthetic train and inference entities overlap")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "synthetic_train.csv", index=False)
    test.to_csv(output / "synthetic_test.csv", index=False)
    if args.prepare_only:
        report = {
            "status": "complete",
            "mode": "prepare_only",
            "train_entities": int(train["entity_id"].nunique()),
            "test_entities": int(test["entity_id"].nunique()),
            "entity_overlap": False,
            "test_target_present": False,
        }
        (output / "status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            "stage=synthetic_generation status=success "
            f"train_entities={report['train_entities']} test_entities={report['test_entities']}"
        )
        return
    bundle = fit_model_bundle(train, SYNTHETIC_SCHEMA, config, model_name="ridge", smoke=True)
    predictions = predict_model_bundle(test, bundle)
    joblib.dump(bundle, output / "model.joblib")
    predictions.to_csv(output / "predictions.csv", index=False)
    report = {
        "status": "complete",
        "model": "ridge",
        "train_entities": int(train["entity_id"].nunique()),
        "test_entities": int(test["entity_id"].nunique()),
        "entity_overlap": False,
        "test_target_present": SYNTHETIC_SCHEMA.target_col in test,
        "prediction_rows": int(len(predictions)),
    }
    (output / "status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "stage=separated_synthetic status=success "
        f"train_entities={report['train_entities']} test_entities={report['test_entities']} "
        f"prediction_rows={report['prediction_rows']}"
    )


if __name__ == "__main__":
    main()
