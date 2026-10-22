from pathlib import Path
from dataclasses import replace

import pytest
import yaml

from local_forecast.schema import ForecastSchema
from local_forecast.validate import validate_panel


def test_schema_round_trip_and_panel_validation(panel, schema, tmp_path: Path):
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(schema.to_dict()), encoding="utf-8")
    loaded = ForecastSchema.from_yaml(path)
    assert loaded == schema
    assert validate_panel(panel, loaded)["entities"] == 12


def test_schema_rejects_placeholders(tmp_path: Path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        "entity_col: CHANGE_ME\ntime_col: t\nknown_future_cols: [x]\n"
        "observed_history_cols: [z]\ntarget_col: y\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CHANGE_ME"):
        ForecastSchema.from_yaml(path)


def test_post_cutoff_observed_values_may_be_unavailable(panel, schema):
    masked = panel.copy()
    row_number = masked.groupby(schema.entity_col).cumcount()
    masked.loc[row_number >= 72, list(schema.observed_history_cols)] = float("nan")
    assert validate_panel(masked, schema)["entities"] == 12


def test_target_may_be_an_observed_history_input(schema):
    updated = replace(
        schema,
        observed_history_cols=(*schema.observed_history_cols, schema.target_col),
    )
    assert schema.target_col in updated.observed_history_cols
    assert schema.target_col not in updated.known_future_cols


def test_inference_allows_historical_target_and_missing_future_target(panel, schema):
    updated = replace(
        schema,
        observed_history_cols=(*schema.observed_history_cols, schema.target_col),
    )
    inference = panel.drop(columns=[*schema.component_cols, *schema.stratify_cols]).copy()
    future_rows = inference.groupby(schema.entity_col).cumcount() >= 72
    inference.loc[future_rows, schema.target_col] = float("nan")
    assert validate_panel(inference, updated, require_targets=False)["entities"] == 12


def test_target_cannot_be_known_future(schema):
    with pytest.raises(ValueError, match="known-future"):
        replace(schema, known_future_cols=(*schema.known_future_cols, schema.target_col))


@pytest.mark.parametrize("identifier", ["entity_id", "hour"])
def test_identifier_and_time_cannot_be_inputs(schema, identifier):
    with pytest.raises(ValueError, match="identifier and time"):
        replace(schema, observed_history_cols=(*schema.observed_history_cols, identifier))
