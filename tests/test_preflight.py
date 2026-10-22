from local_forecast.config import load_run_config
from local_forecast.preflight import run_preflight


def test_preflight_accepts_target_free_inference(panel, schema):
    train = panel.copy()
    test = panel.copy()
    test["entity_id"] = "inference_" + test["entity_id"]
    test = test.drop(columns=[schema.target_col, *schema.component_cols, *schema.stratify_cols])
    rows = test.groupby(schema.entity_col).cumcount()
    test.loc[rows >= 72, list(schema.observed_history_cols)] = float("nan")
    config = load_run_config("configs/base.example.yaml")
    report = run_preflight(train, test, schema, config)
    assert report["status"] == "PASS"
    assert report["raw_rows_included"] is False
    assert report["entity_identifiers_included"] is False
    assert report["target_values_included"] is False


def test_preflight_warns_and_accepts_unsorted_valid_source(panel, schema):
    train = panel.sort_values([schema.entity_col, schema.time_col], ascending=[True, False])
    test = panel.copy()
    test[schema.entity_col] = "inference_" + test[schema.entity_col]
    test = test.drop(columns=[schema.target_col, *schema.component_cols, *schema.stratify_cols])
    config = load_run_config("configs/base.example.yaml")
    report = run_preflight(train, test, schema, config)
    assert report["status"] == "PASS"
    assert any(
        check["name"] == "training_source_order" and check["status"] == "WARN"
        for check in report["checks"]
    )
