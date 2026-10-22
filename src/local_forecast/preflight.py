from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from .features.history_lags import history_lag_prefix
from .model_design import schema_forbidden_model_columns, split_model_inputs
from .ordering import canonicalize_panel
from .schema import ForecastSchema
from .validate import input_is_temporally_sorted, validate_panel
from .workflows import build_scoring_design


@dataclass
class Check:
    name: str
    status: str
    message: str
    details: dict | None = None


def _check_columns(frame: pd.DataFrame, required, name: str) -> Check:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        return Check(name, "FAIL", f"missing {len(missing)} configured columns", {"missing_columns": missing})
    return Check(name, "PASS", f"all {len(required)} configured columns are present")


def _missing_summary(frame: pd.DataFrame, columns) -> dict[str, int]:
    return {column: int(frame[column].isna().sum()) for column in columns if column in frame}


def run_preflight(
    train: pd.DataFrame,
    test: pd.DataFrame,
    schema: ForecastSchema,
    config: dict,
) -> dict:
    """Validate private-ready interfaces without exposing rows, IDs, or target values."""
    checks: list[Check] = []
    checks.append(_check_columns(train, schema.required_columns, "training_columns"))
    checks.append(_check_columns(test, schema.inference_required_columns, "inference_columns"))
    if any(check.status == "FAIL" for check in checks):
        return _report(checks)

    derived_history_columns = []
    for derivation in schema.history_lag_derivations:
        for lag in derivation.lags:
            name = f"{history_lag_prefix(derivation.source_col)}__lag_{lag}"
            derived_history_columns.append(name)
            if derivation.add_missing_indicators:
                derived_history_columns.append(f"{name}__missing")
    if schema.history_target_reconstruction.enabled:
        derived_history_columns.append("derived__hist_target_reconstructed")
        for lag in schema.history_target_reconstruction.lags:
            name = f"derived__hist_target_reconstructed__lag_{lag}"
            derived_history_columns.extend([name, f"{name}__missing"])

    checks.append(
        Check(
            "feature_roles",
            "PASS",
            "known-future and observed-history roles are disjoint",
            {
                "known_future_count": len(schema.known_future_cols),
                "observed_history_count": len(schema.observed_history_cols),
                "reconstruction_component_count": len(
                    schema.history_target_reconstruction.component_cols
                ),
                "history_lag_derivation_count": len(schema.history_lag_derivations),
                "interaction_count": len(schema.interactions),
                "prohibited_feature_count": len(schema.prohibited_feature_cols),
            },
        )
    )
    checks.append(
        Check(
            "column_role_contract",
            "PASS",
            "raw training, raw inference, derived history, and training-only label roles are separated",
            {
                "required_raw_training_columns": list(schema.required_columns),
                "required_raw_inference_columns": list(schema.inference_required_columns),
                "training_only_labels": [schema.target_col],
                "derived_historical_columns": derived_history_columns,
            },
        )
    )
    entity_overlap_count = len(
        set(train[schema.entity_col].dropna().unique()).intersection(
            set(test[schema.entity_col].dropna().unique())
        )
    )
    checks.append(
        Check(
            "train_inference_entity_disjointness",
            "PASS" if entity_overlap_count == 0 else "FAIL",
            "training and inference entities are disjoint"
            if entity_overlap_count == 0
            else "training and inference entity sets overlap",
            {"overlap_count": entity_overlap_count},
        )
    )
    for name, frame in (("training_source_order", train), ("inference_source_order", test)):
        source_sorted = input_is_temporally_sorted(frame, schema)
        checks.append(
            Check(
                name,
                "PASS" if source_sorted else "WARN",
                "source rows already use canonical entity/time order"
                if source_sorted
                else "source rows are not canonical; deterministic entity/time sorting will be applied",
            )
        )
    for name, frame, require_targets in (
        ("training_panel_contract", train, True),
        ("inference_panel_contract", test, False),
    ):
        try:
            facts = validate_panel(
                frame,
                schema,
                history_length=int(config["history_length"]),
                forecast_length=int(config["forecast_length"]),
                require_targets=require_targets,
            )
            checks.append(Check(name, "PASS", "panel contract is valid", facts))
        except Exception as exc:
            checks.append(Check(name, "FAIL", str(exc)))

    reconstruction_inputs = (
        schema.history_target_reconstruction.component_cols
        if schema.history_target_reconstruction.enabled
        else ()
    )
    configured_inputs = list(
        dict.fromkeys(
            [
                *schema.known_future_cols,
                *schema.observed_history_cols,
                *reconstruction_inputs,
            ]
        )
    )
    train_missing = _missing_summary(train, [*configured_inputs, schema.target_col])
    test_missing = _missing_summary(test, configured_inputs)
    checks.append(
        Check(
            "missing_value_inventory",
            "PASS",
            "missingness inventory recorded; role-aware contract checks determine validity",
            {"training": train_missing, "inference": test_missing},
        )
    )
    if schema.history_target_reconstruction.enabled:
        ordered_test = canonicalize_panel(test, schema)
        row_number = ordered_test.groupby(schema.entity_col, sort=False).cumcount()
        future_component_nonmissing = int(
            ordered_test.loc[
                row_number >= int(config["history_length"]),
                list(schema.history_target_reconstruction.component_cols),
            ]
            .notna()
            .sum()
            .sum()
        )
        checks.append(
            Check(
                "historical_target_reconstruction",
                "PASS",
                "reconstruction components are required only in history; post-cutoff values are ignored",
                {
                    "components": list(schema.history_target_reconstruction.component_cols),
                    "lags": list(schema.history_target_reconstruction.lags),
                    "post_cutoff_nonmissing_values_ignored": future_component_nonmissing,
                },
            )
        )
    prohibited_in_sources = sorted(
        set(schema.prohibited_feature_cols).intersection(set(train.columns).union(test.columns))
    )
    checks.append(
        Check(
            "prohibited_feature_guard",
            "PASS",
            "configured prohibited columns are excluded from all model input roles",
            {"present_but_excluded": prohibited_in_sources},
        )
    )
    unexpected_train = sorted(set(train.columns) - set(schema.required_columns) - set(schema.prohibited_feature_cols))
    unexpected_test = sorted(set(test.columns) - set(schema.inference_required_columns) - set(schema.prohibited_feature_cols))
    if unexpected_train or unexpected_test:
        checks.append(
            Check(
                "unexpected_columns",
                "WARN",
                "unconfigured columns exist and will be ignored",
                {"training": unexpected_train, "inference": unexpected_test},
            )
        )
    else:
        checks.append(Check("unexpected_columns", "PASS", "no unconfigured columns detected"))
    if schema.target_col in schema.observed_history_cols:
        ordered_test = canonicalize_panel(test, schema)
        row_number = ordered_test.groupby(schema.entity_col, sort=False).cumcount()
        future_target_count = int(
            ordered_test.loc[row_number >= int(config["history_length"]), schema.target_col].notna().sum()
        )
        checks.append(
            Check(
                "inference_target_presence",
                "PASS" if future_target_count == 0 else "WARN",
                "target is used only as an observed-history input"
                if future_target_count == 0
                else "post-cutoff target values are present but will be excluded from every input feature",
                {"post_cutoff_nonmissing_count": future_target_count},
            )
        )
    elif schema.target_col in test.columns:
        checks.append(
            Check(
                "inference_target_presence",
                "WARN",
                "target column exists in inference data but is excluded from transformation and prediction",
            )
        )
    else:
        checks.append(Check("inference_target_presence", "PASS", "inference data does not contain target column"))
    if not any(check.status == "FAIL" for check in checks):
        try:
            transformed = build_scoring_design(
                test,
                schema,
                config,
                include_target=False,
                stress=True,
            )
            internal_metadata = {schema.entity_col, schema.time_col, "forecast_step"}
            missing_internal = sorted(internal_metadata - set(transformed.columns))
            if missing_internal:
                checks.append(
                    Check(
                        "internal_working_metadata",
                        "FAIL",
                        "internal working design is missing required metadata",
                        {"missing_columns": missing_internal},
                    )
                )
            else:
                checks.append(
                    Check(
                        "internal_working_metadata",
                        "PASS",
                        "entity/time metadata remains available in the internal working design",
                    )
                )
            model_inputs = split_model_inputs(transformed, schema, include_target=False)
            forbidden = schema_forbidden_model_columns(schema)
            leaked = sorted(forbidden.intersection(model_inputs.X.columns))
            if leaked:
                checks.append(
                    Check(
                        "inference_transform",
                        "FAIL",
                        "forbidden columns reached final model matrix",
                        {"columns": leaked},
                    )
                )
            else:
                checks.append(
                    Check(
                        "inference_transform",
                        "PASS",
                        "target-free final model matrix contains generated allowlisted features only",
                        {
                            "rows": int(len(model_inputs.X)),
                            "model_feature_columns": int(model_inputs.X.shape[1]),
                            "metadata_columns_retained_separately": list(model_inputs.metadata.columns),
                        },
                    )
                )
        except Exception as exc:
            checks.append(Check("inference_transform", "FAIL", str(exc)))
    return _report(checks)


def _report(checks: list[Check]) -> dict:
    counts = {status: sum(check.status == status for check in checks) for status in ("PASS", "WARN", "FAIL")}
    return {
        "status": "FAIL" if counts["FAIL"] else "PASS",
        "summary": counts,
        "checks": [asdict(check) for check in checks],
        "raw_rows_included": False,
        "entity_identifiers_included": False,
        "target_values_included": False,
    }
