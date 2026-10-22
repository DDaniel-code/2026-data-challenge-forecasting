"""Leakage-safe post-processing for an explicitly approved OOF export.

This module is deliberately independent of the forecasting pipeline.  It never
discovers data or artifacts: callers provide one canonical OOF table and an
explicit logical-to-physical column contract.  The only fitting performed here
is deterministic convex blending/reconciliation on OOF predictions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable

import json

import numpy as np
import pandas as pd

from local_forecast.ensemble.optimize import optimize_simplex_weights


HORIZONS = (1, 6, 24, 48)
MODEL_COLUMNS = ("pred_et", "pred_lgbm", "pred_catboost")
REQUIRED_LOGICAL_COLUMNS = (
    "entity_id",
    "origin_timestamp",
    "horizon",
    "fold_id",
    "y_true",
    *MODEL_COLUMNS,
    "pred_current_ensemble",
)
PREDICTION_COLUMNS = (*MODEL_COLUMNS, "pred_current_ensemble")
LAMBDA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class InputContract:
    """Explicit mapping between approved-export fields and lab semantics."""

    oof_file: str
    columns: dict[str, str]
    horizon_unit: str | None
    early_window: dict[str, str] | None
    crossfit_weights_file: str | None

    @classmethod
    def from_json(cls, path: str | Path) -> "InputContract":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != 1:
            raise ValueError("input contract must be a version 1 JSON object")
        columns = raw.get("columns")
        if not isinstance(columns, dict):
            raise ValueError("input contract requires a columns mapping")
        missing = sorted(set(REQUIRED_LOGICAL_COLUMNS) - set(columns))
        if missing:
            raise ValueError(f"input contract is missing logical columns: {missing}")
        if len(set(columns.values())) != len(columns):
            raise ValueError("input contract maps multiple logical fields to one physical column")
        target_timestamp = columns.get("target_timestamp")
        horizon_unit = raw.get("horizon_unit")
        if not target_timestamp and horizon_unit != "hours":
            raise ValueError(
                "horizon_unit must be 'hours' when canonical target_timestamp is not supplied"
            )
        early_window = raw.get("early_window")
        if early_window is not None:
            if not isinstance(early_window, dict) or set(early_window) != {"start", "end"}:
                raise ValueError("early_window must contain exactly start and end")
        oof_file = raw.get("canonical_oof_file", "canonical_oof.csv")
        if not isinstance(oof_file, str) or not oof_file:
            raise ValueError("canonical_oof_file must be a non-empty relative filename")
        if Path(oof_file).is_absolute() or ".." in Path(oof_file).parts:
            raise ValueError("canonical_oof_file must remain inside the approved input directory")
        weights_file = raw.get("crossfit_weights_file")
        if weights_file is not None:
            if not isinstance(weights_file, str) or Path(weights_file).is_absolute() or ".." in Path(weights_file).parts:
                raise ValueError("crossfit_weights_file must be a relative filename inside approved input")
        return cls(
            oof_file=oof_file,
            columns=columns,
            horizon_unit=horizon_unit,
            early_window=early_window,
            crossfit_weights_file=weights_file,
        )


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rmse(y_true: Iterable[float], prediction: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=float)
    pred = np.asarray(list(prediction), dtype=float)
    if len(y) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(y - pred))))


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.ndarray,)):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _sorted_folds(frame: pd.DataFrame) -> list[Any]:
    return sorted(frame["fold_id"].unique().tolist(), key=lambda value: str(value))


def load_approved_oof(input_dir: str | Path, contract_path: str | Path) -> tuple[pd.DataFrame, InputContract, dict[str, Any]]:
    """Read exactly the table named by a contract; perform no directory discovery."""
    root = Path(input_dir).resolve()
    contract = InputContract.from_json(contract_path)
    source = (root / contract.oof_file).resolve()
    if source.parent != root:
        raise ValueError("canonical OOF file must be directly inside the approved input directory")
    if not source.is_file():
        raise FileNotFoundError(f"approved canonical OOF file is absent: {source.name}")
    raw = pd.read_csv(source)
    physical = list(contract.columns.values())
    missing = sorted(set(physical) - set(raw.columns))
    if missing:
        raise ValueError(f"approved OOF table is missing mapped physical columns: {missing}")
    frame = raw.loc[:, physical].rename(columns={value: key for key, value in contract.columns.items()}).copy()
    frame["origin_timestamp"] = pd.to_datetime(frame["origin_timestamp"], errors="raise", utc=True)
    frame["horizon"] = pd.to_numeric(frame["horizon"], errors="raise").astype(int)
    if set(frame["horizon"].unique()) != set(HORIZONS):
        raise ValueError(f"approved OOF must contain exactly horizons {HORIZONS}")
    numeric = ["y_true", *PREDICTION_COLUMNS]
    if "persistence_pred" in frame:
        numeric.append("persistence_pred")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"approved OOF contains non-finite values in {column}")
    if "target_timestamp" in frame:
        frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"], errors="raise", utc=True)
        expected = frame["origin_timestamp"] + pd.to_timedelta(frame["horizon"], unit="h")
        if not frame["target_timestamp"].equals(expected):
            raise ValueError("canonical target_timestamp is inconsistent with origin_timestamp + horizon hours")
    else:
        frame["target_timestamp"] = frame["origin_timestamp"] + pd.to_timedelta(
            frame["horizon"], unit="h"
        )
    if frame[["entity_id", "origin_timestamp", "horizon"]].duplicated().any():
        raise ValueError("approved OOF has duplicate entity/origin/horizon row identities")
    entity_folds = frame.groupby("entity_id", dropna=False)["fold_id"].nunique()
    if (entity_folds != 1).any():
        raise ValueError("entity appears in more than one locked fold")
    folds = _sorted_folds(frame)
    if len(folds) != 5:
        raise ValueError("approved OOF must use exactly five county folds")
    target_consistency = frame.groupby(["entity_id", "target_timestamp"], dropna=False)["y_true"].agg(
        lambda values: np.ptp(values.to_numpy(dtype=float))
    )
    if (target_consistency > 1e-10).any():
        raise ValueError("rows mapped to the same entity/target timestamp disagree on y_true")
    manifest = {
        "input_dir": str(root),
        "canonical_oof_file": source.name,
        "canonical_oof_sha256": _sha256(source),
        "rows": int(len(frame)),
        "logical_to_physical_columns": contract.columns,
        "folds": [str(fold) for fold in folds],
        "horizons": list(HORIZONS),
        "persistence_available": "persistence_pred" in frame.columns,
    }
    if contract.crossfit_weights_file is not None:
        weights_path = (root / contract.crossfit_weights_file).resolve()
        if weights_path.parent != root or not weights_path.is_file():
            raise ValueError("approved crossfit_weights_file is absent or outside input directory")
        manifest["crossfit_weights_file"] = weights_path.name
        manifest["crossfit_weights_sha256"] = _sha256(weights_path)
        manifest["current_crossfit_weights"] = json.loads(weights_path.read_text(encoding="utf-8"))
    return frame, contract, manifest


def clip_predictions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the non-negative projection and retain a complete audit trail."""
    result = frame.copy()
    audit: dict[str, Any] = {}
    columns = [*PREDICTION_COLUMNS]
    if "persistence_pred" in result:
        columns.append("persistence_pred")
    for column in columns:
        before = result[column].to_numpy(dtype=float)
        after = np.clip(before, 0.0, None)
        result[column] = after
        per_horizon = {}
        for horizon in HORIZONS:
            mask = result["horizon"].to_numpy() == horizon
            per_horizon[f"h{horizon}"] = {
                "negative_values_clipped": int((before[mask] < 0).sum()),
                "rmse_before": _rmse(result.loc[mask, "y_true"], before[mask]),
                "rmse_after": _rmse(result.loc[mask, "y_true"], after[mask]),
            }
        audit[column] = per_horizon
    return result, audit


def _candidate_columns(candidate: str) -> tuple[str, ...]:
    choices = {
        "three_model_simplex": MODEL_COLUMNS,
        "extra_trees": ("pred_et",),
        "lightgbm": ("pred_lgbm",),
        "catboost": ("pred_catboost",),
        "et_catboost_simplex": ("pred_et", "pred_catboost"),
        "lgbm_catboost_simplex": ("pred_lgbm", "pred_catboost"),
    }
    return choices[candidate]


def candidate_set(horizon: int) -> tuple[str, ...]:
    if horizon in (1, 6):
        return ("three_model_simplex", "extra_trees")
    if horizon == 24:
        return ("three_model_simplex", "extra_trees", "et_catboost_simplex")
    if horizon == 48:
        return ("three_model_simplex", "lightgbm", "catboost", "lgbm_catboost_simplex")
    raise ValueError(f"unsupported horizon: {horizon}")


def _fit_candidate(frame: pd.DataFrame, candidate: str) -> dict[str, Any]:
    columns = _candidate_columns(candidate)
    if len(columns) == 1:
        return {"candidate": candidate, "columns": list(columns), "weights": [1.0]}
    weights = optimize_simplex_weights(frame.loc[:, columns].to_numpy(), frame["y_true"].to_numpy())
    return {"candidate": candidate, "columns": list(columns), "weights": weights.tolist()}


def _apply_candidate(frame: pd.DataFrame, fitted: dict[str, Any]) -> np.ndarray:
    values = frame.loc[:, fitted["columns"]].to_numpy(dtype=float) @ np.asarray(fitted["weights"], dtype=float)
    return np.clip(values, 0.0, None)


def _inner_candidate_score(meta_train: pd.DataFrame, horizon: int, candidate: str) -> tuple[float, np.ndarray, dict[str, Any]]:
    subset = meta_train.loc[meta_train["horizon"] == horizon]
    prediction = pd.Series(np.nan, index=subset.index, dtype=float)
    folds = _sorted_folds(subset)
    fold_weights: dict[str, Any] = {}
    for fold in folds:
        inner_train = subset.loc[subset["fold_id"] != fold]
        inner_valid = subset.loc[subset["fold_id"] == fold]
        fitted = _fit_candidate(inner_train, candidate)
        prediction.loc[inner_valid.index] = _apply_candidate(inner_valid, fitted)
        fold_weights[str(fold)] = fitted["weights"]
    if prediction.isna().any():
        raise AssertionError("inner cross-fit did not cover meta-training rows")
    return _rmse(subset["y_true"], prediction), prediction.to_numpy(), fold_weights


def evaluate_outer_fold(frame: pd.DataFrame, outer_fold: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit the entire strategy/reconciliation policy without held-out-fold targets."""
    meta_train = frame.loc[frame["fold_id"] != outer_fold].copy()
    held_out = frame.loc[frame["fold_id"] == outer_fold].copy()
    if meta_train.empty or held_out.empty:
        raise ValueError("outer fold requires non-empty meta-training and held-out rows")
    meta_policy = pd.Series(np.nan, index=meta_train.index, dtype=float)
    held_policy = pd.Series(np.nan, index=held_out.index, dtype=float)
    policy_log: dict[str, Any] = {}
    for horizon in HORIZONS:
        scores: dict[str, float] = {}
        inner_predictions: dict[str, np.ndarray] = {}
        inner_weights: dict[str, Any] = {}
        for candidate in candidate_set(horizon):
            score, prediction, weights = _inner_candidate_score(meta_train, horizon, candidate)
            scores[candidate] = score
            inner_predictions[candidate] = prediction
            inner_weights[candidate] = weights
        selected = min(candidate_set(horizon), key=lambda candidate: (scores[candidate], candidate))
        train_rows = meta_train.loc[meta_train["horizon"] == horizon]
        held_rows = held_out.loc[held_out["horizon"] == horizon]
        final_fit = _fit_candidate(train_rows, selected)
        meta_policy.loc[train_rows.index] = inner_predictions[selected]
        held_policy.loc[held_rows.index] = _apply_candidate(held_rows, final_fit)
        policy_log[f"h{horizon}"] = {
            "inner_rmse": scores,
            "selected_strategy": selected,
            "inner_fold_weights": inner_weights[selected],
            "outer_train_weights": final_fit["weights"],
            "columns": final_fit["columns"],
        }
    if meta_policy.isna().any() or held_policy.isna().any():
        raise AssertionError("horizon policy did not cover every row")
    meta_train["pred_horizon_policy"] = meta_policy
    held_out["pred_horizon_policy"] = held_policy
    train_tau, held_tau, reconciliation_log = fit_and_apply_tau_reconciliation(
        meta_train,
        held_out,
        prediction_col="pred_horizon_policy",
        equal_col="pred_tau_equal",
        learned_col="pred_tau_learned",
    )
    held_out["pred_tau_equal"] = held_tau["pred_tau_equal"]
    held_out["pred_tau_learned"] = held_tau["pred_tau_learned"]
    _, held_current_tau, current_reconciliation_log = fit_and_apply_tau_reconciliation(
        meta_train,
        held_out,
        prediction_col="pred_current_ensemble",
        equal_col="pred_tau_equal_current",
        learned_col="pred_tau_learned_current",
    )
    held_out["pred_tau_equal_current"] = held_current_tau["pred_tau_equal_current"]
    held_out["pred_tau_learned_current"] = held_current_tau["pred_tau_learned_current"]
    current_inner_evidence, inner_evidence_log = crossfit_tau_reconciliation_evidence(
        meta_train,
        prediction_col="pred_current_ensemble",
        equal_col="pred_tau_equal_current",
        learned_col="pred_tau_learned_current",
    )
    selection_log: dict[str, Any] = {}
    held_out["pred_selective_tau"] = np.nan
    for horizon in HORIZONS:
        evidence_rows = current_inner_evidence.loc[current_inner_evidence["horizon"] == horizon]
        current_rmse = _rmse(evidence_rows["y_true"], evidence_rows["pred_current_ensemble"])
        learned_rmse = _rmse(evidence_rows["y_true"], evidence_rows["pred_tau_learned_current"])
        # The deterministic tie-break keeps the simpler unreconciled baseline.
        selected = min(
            ("current_ensemble", current_rmse),
            ("learned_tau_current", learned_rmse),
            key=lambda item: (item[1], item[0] != "current_ensemble"),
        )[0]
        held_rows = held_out["horizon"] == horizon
        source_column = (
            "pred_current_ensemble"
            if selected == "current_ensemble"
            else "pred_tau_learned_current"
        )
        held_out.loc[held_rows, "pred_selective_tau"] = held_out.loc[held_rows, source_column]
        selection_log[f"h{horizon}"] = {
            "crossfit_rmse": {
                "current_ensemble": current_rmse,
                "learned_tau_current": learned_rmse,
            },
            "selected_policy": selected,
        }
    if held_out["pred_selective_tau"].isna().any():
        raise AssertionError("selective tau policy did not cover held-out rows")
    return held_out, {
        "outer_fold": str(outer_fold),
        "horizon_policy": policy_log,
        "tau_reconciliation_horizon_policy": reconciliation_log,
        "tau_reconciliation_current_ensemble": current_reconciliation_log,
        "selective_tau": {
            "per_horizon_selection": selection_log,
            "inner_crossfit_reconciliation": inner_evidence_log,
        },
        "meta_train_rows": int(len(train_tau)),
        "held_out_rows": int(len(held_out)),
    }


def _tau_groups(frame: pd.DataFrame, prediction_col: str) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    grouped = frame.groupby(["entity_id", "target_timestamp"], sort=True, dropna=False)
    for (_, _), rows in grouped:
        rows = rows.sort_values("horizon")
        if rows["horizon"].duplicated().any():
            raise ValueError("duplicate horizons for one entity/target timestamp")
        horizons = tuple(int(value) for value in rows["horizon"])
        pattern = "+".join(f"h{horizon}" for horizon in horizons)
        groups.append(
            {
                "index": rows.index.to_numpy(),
                "horizons": horizons,
                "pattern": pattern,
                "prediction": rows[prediction_col].to_numpy(dtype=float),
                "y_true": float(rows["y_true"].iloc[0]),
            }
        )
    return groups


def _fit_pattern_weights(groups: list[dict[str, Any]]) -> dict[str, list[float]]:
    by_pattern: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in groups:
        by_pattern[group["pattern"]].append(group)
    weights: dict[str, list[float]] = {}
    for pattern, members in by_pattern.items():
        if len(members[0]["horizons"]) == 1:
            weights[pattern] = [1.0]
            continue
        matrix = np.vstack([member["prediction"] for member in members])
        truth = np.asarray([member["y_true"] for member in members])
        weights[pattern] = optimize_simplex_weights(matrix, truth).tolist()
    return weights


def _reconciliation_components(
    groups: list[dict[str, Any]], weights: dict[str, list[float]]
) -> tuple[dict[Any, float], dict[Any, float], list[str]]:
    """Return equal-average and unshrunk learned predictions for every original row."""
    equal_values: dict[Any, float] = {}
    raw_learned_values: dict[Any, float] = {}
    fallback_patterns: list[str] = []
    for group in groups:
        equal = float(np.clip(np.mean(group["prediction"]), 0.0, None))
        pattern_weights = weights.get(group["pattern"])
        if pattern_weights is None:
            raw_learned = equal
            fallback_patterns.append(group["pattern"])
        else:
            raw_learned = float(
                np.clip(group["prediction"] @ np.asarray(pattern_weights, dtype=float), 0.0, None)
            )
        for index in group["index"]:
            equal_values[index] = equal
            raw_learned_values[index] = raw_learned
    return equal_values, raw_learned_values, sorted(set(fallback_patterns))


def _reconcile_groups(
    groups: list[dict[str, Any]], weights: dict[str, list[float]], lambdas: dict[str, float]
) -> tuple[dict[Any, float], dict[Any, float], list[str]]:
    equal_values, raw_learned_values, fallback_patterns = _reconciliation_components(groups, weights)
    learned_values: dict[Any, float] = {}
    for group in groups:
        shrinkage = float(lambdas.get(group["pattern"], 0.0))
        for index in group["index"]:
            learned_values[index] = float(
                np.clip(
                    shrinkage * raw_learned_values[index]
                    + (1.0 - shrinkage) * equal_values[index],
                    0.0,
                    None,
                )
            )
    return equal_values, learned_values, fallback_patterns


def _select_lambdas(
    meta_train: pd.DataFrame, prediction_col: str
) -> tuple[dict[str, float], dict[str, Any]]:
    """Use only cross-fitted predictions from the four outer-training folds to choose lambda."""
    folds = _sorted_folds(meta_train)
    records: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    weights_by_inner_fold: dict[str, Any] = {}
    for inner_fold in folds:
        inner_train = meta_train.loc[meta_train["fold_id"] != inner_fold]
        inner_valid = meta_train.loc[meta_train["fold_id"] == inner_fold]
        weights = _fit_pattern_weights(_tau_groups(inner_train, prediction_col))
        equal, raw_learned, _ = _reconciliation_components(
            _tau_groups(inner_valid, prediction_col), weights
        )
        weights_by_inner_fold[str(inner_fold)] = weights
        for group in _tau_groups(inner_valid, prediction_col):
            index = group["index"][0]
            records[group["pattern"]].append((group["y_true"], equal[index], raw_learned[index]))
    lambdas: dict[str, float] = {}
    selection: dict[str, Any] = {}
    for pattern, values in records.items():
        truth = np.asarray([value[0] for value in values])
        equal = np.asarray([value[1] for value in values])
        learned = np.asarray([value[2] for value in values])
        scores = {
            str(value): float(np.mean(np.square(truth - (value * learned + (1.0 - value) * equal))))
            for value in LAMBDA_GRID
        }
        chosen = min(LAMBDA_GRID, key=lambda value: (scores[str(value)], value))
        lambdas[pattern] = float(chosen)
        selection[pattern] = {"lambda_grid_mse": scores, "selected_lambda": float(chosen), "groups": len(values)}
    return lambdas, {"crossfit_weights": weights_by_inner_fold, "lambda_selection": selection}


def fit_and_apply_tau_reconciliation(
    meta_train: pd.DataFrame,
    held_out: pd.DataFrame,
    *,
    prediction_col: str,
    equal_col: str,
    learned_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit learned tau reconciliation and shrinkage without held-out fold labels."""
    lambdas, lambda_log = _select_lambdas(meta_train, prediction_col)
    final_weights = _fit_pattern_weights(_tau_groups(meta_train, prediction_col))
    train_equal, train_learned, _ = _reconcile_groups(
        _tau_groups(meta_train, prediction_col), final_weights, lambdas
    )
    held_equal, held_learned, fallbacks = _reconcile_groups(
        _tau_groups(held_out, prediction_col), final_weights, lambdas
    )
    meta_train = meta_train.copy()
    held_out = held_out.copy()
    meta_train[equal_col] = pd.Series(train_equal)
    meta_train[learned_col] = pd.Series(train_learned)
    held_out[equal_col] = pd.Series(held_equal)
    held_out[learned_col] = pd.Series(held_learned)
    if held_out[[equal_col, learned_col]].isna().any().any():
        raise AssertionError("tau reconciliation did not cover held-out rows")
    return meta_train, held_out, {
        "input_prediction": prediction_col,
        "final_pattern_weights": final_weights,
        "selected_lambdas": lambdas,
        "unseen_held_out_patterns_fell_back_to_equal_average": fallbacks,
        **lambda_log,
    }


def crossfit_tau_reconciliation_evidence(
    frame: pd.DataFrame,
    *,
    prediction_col: str,
    equal_col: str,
    learned_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build nested inner-fold evidence for choosing between a raw and tau-reconciled path.

    For every evidence fold, both learned pattern weights and shrinkage lambda are selected using
    only the other folds. This makes the returned learned prediction safe to compare against the
    existing OOF current ensemble when selecting a policy for an outer fold.
    """
    evidence = frame.copy()
    evidence[equal_col] = np.nan
    evidence[learned_col] = np.nan
    log: dict[str, Any] = {}
    for evidence_fold in _sorted_folds(frame):
        decision_train = frame.loc[frame["fold_id"] != evidence_fold]
        evidence_rows = frame.loc[frame["fold_id"] == evidence_fold]
        lambdas, lambda_log = _select_lambdas(decision_train, prediction_col)
        weights = _fit_pattern_weights(_tau_groups(decision_train, prediction_col))
        equal, learned, fallbacks = _reconcile_groups(
            _tau_groups(evidence_rows, prediction_col), weights, lambdas
        )
        evidence.loc[evidence_rows.index, equal_col] = pd.Series(equal)
        evidence.loc[evidence_rows.index, learned_col] = pd.Series(learned)
        log[str(evidence_fold)] = {
            "final_pattern_weights": weights,
            "selected_lambdas": lambdas,
            "unseen_evidence_patterns_fell_back_to_equal_average": fallbacks,
            **lambda_log,
        }
    if evidence[[equal_col, learned_col]].isna().any().any():
        raise AssertionError("inner cross-fit tau reconciliation did not cover every row")
    return evidence, log


def run_nested_evaluation(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct predictions that are entirely out of their outer county fold."""
    all_held: list[pd.DataFrame] = []
    logs: dict[str, Any] = {}
    for outer_fold in _sorted_folds(frame):
        held, log = evaluate_outer_fold(frame, outer_fold)
        all_held.append(held)
        logs[str(outer_fold)] = log
    result = pd.concat(all_held, axis=0).sort_index()
    if not result.index.equals(frame.index) or result["fold_id"].equals(frame["fold_id"]) is False:
        raise AssertionError("outer cross-fit did not preserve row identities and folds")
    return result, logs


def residual_correlations(frame: pd.DataFrame) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for horizon in HORIZONS:
        subset = frame.loc[frame["horizon"] == horizon]
        residuals = pd.DataFrame(
            {column: subset["y_true"].to_numpy() - subset[column].to_numpy() for column in MODEL_COLUMNS}
        )
        output[f"h{horizon}"] = {
            "pearson": residuals.corr().to_dict(),
            "covariance": residuals.cov().to_dict(),
        }
    return output


def metrics_by_horizon(frame: pd.DataFrame, prediction_columns: Iterable[str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for column in prediction_columns:
        per_horizon = {}
        for horizon in HORIZONS:
            subset = frame.loc[frame["horizon"] == horizon]
            per_horizon[f"h{horizon}"] = _rmse(subset["y_true"], subset[column])
        metrics[column] = {"per_horizon_rmse": per_horizon, "pooled_rmse": _rmse(frame["y_true"], frame[column])}
    return metrics


def comparison_vs_baseline(
    frame: pd.DataFrame, *, candidate_col: str, baseline_col: str
) -> dict[str, Any]:
    """Held-out delta metrics without pooling away horizon-level regressions."""
    per_horizon: dict[str, Any] = {}
    for horizon in HORIZONS:
        rows = frame.loc[frame["horizon"] == horizon]
        candidate_rmse = _rmse(rows["y_true"], rows[candidate_col])
        baseline_rmse = _rmse(rows["y_true"], rows[baseline_col])
        per_horizon[f"h{horizon}"] = {
            "delta_rmse": candidate_rmse - baseline_rmse,
            "fold_delta_rmse": {
                str(fold): _rmse(fold_rows["y_true"], fold_rows[candidate_col])
                - _rmse(fold_rows["y_true"], fold_rows[baseline_col])
                for fold, fold_rows in rows.groupby("fold_id", sort=True)
            },
        }
    return {
        "per_horizon": per_horizon,
        "pooled_delta_rmse": _rmse(frame["y_true"], frame[candidate_col])
        - _rmse(frame["y_true"], frame[baseline_col]),
    }


def selective_tau_summary(policy_log: dict[str, Any]) -> dict[str, Any]:
    """Record selector stability; acceptance remains a human decision based on held-out evidence."""
    summary: dict[str, Any] = {}
    for horizon in HORIZONS:
        selected_by_outer_fold = {
            str(outer_fold): log["selective_tau"]["per_horizon_selection"][f"h{horizon}"][
                "selected_policy"
            ]
            for outer_fold, log in policy_log.items()
        }
        summary[f"h{horizon}"] = {
            "selected_by_outer_fold": selected_by_outer_fold,
            "stable_across_outer_folds": len(set(selected_by_outer_fold.values())) == 1,
        }
    return summary


def baseline_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    prediction_ranges = {}
    for column in PREDICTION_COLUMNS:
        prediction_ranges[column] = {}
        for horizon in HORIZONS:
            values = frame.loc[frame["horizon"] == horizon, column]
            prediction_ranges[column][f"h{horizon}"] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "negative_count_before_clipping": int((values < 0).sum()),
            }
    folds = {
        str(fold): {"rows": int((frame["fold_id"] == fold).sum()), "entities": int(frame.loc[frame["fold_id"] == fold, "entity_id"].nunique())}
        for fold in _sorted_folds(frame)
    }
    return {
        "rows": int(len(frame)),
        "rows_per_horizon": {f"h{h}": int((frame["horizon"] == h).sum()) for h in HORIZONS},
        "unique_entities": int(frame["entity_id"].nunique()),
        "fold_sizes": folds,
        "target": {"min": float(frame["y_true"].min()), "max": float(frame["y_true"].max()), "mean": float(frame["y_true"].mean())},
        "prediction_ranges": prediction_ranges,
    }


def paired_county_bootstrap(
    frame: pd.DataFrame,
    *,
    candidate_col: str,
    baseline_col: str,
    replicates: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for horizon in HORIZONS:
        subset = frame.loc[frame["horizon"] == horizon]
        grouped = list(subset.groupby("entity_id", sort=True))
        candidate_sse = np.asarray([np.square(rows["y_true"] - rows[candidate_col]).sum() for _, rows in grouped])
        baseline_sse = np.asarray([np.square(rows["y_true"] - rows[baseline_col]).sum() for _, rows in grouped])
        counts = np.asarray([len(rows) for _, rows in grouped])
        draws = rng.integers(0, len(grouped), size=(replicates, len(grouped)))
        candidate_rmse = np.sqrt(candidate_sse[draws].sum(axis=1) / counts[draws].sum(axis=1))
        baseline_rmse = np.sqrt(baseline_sse[draws].sum(axis=1) / counts[draws].sum(axis=1))
        delta = candidate_rmse - baseline_rmse
        fold_deltas = {
            str(fold): _rmse(rows["y_true"], rows[candidate_col]) - _rmse(rows["y_true"], rows[baseline_col])
            for fold, rows in subset.groupby("fold_id", sort=True)
        }
        output[f"h{horizon}"] = {
            "mean_delta_rmse": float(delta.mean()),
            "median_delta_rmse": float(np.median(delta)),
            "p2_5_delta_rmse": float(np.quantile(delta, 0.025)),
            "p97_5_delta_rmse": float(np.quantile(delta, 0.975)),
            "fraction_improved": float((delta < 0).mean()),
            "fold_delta_rmse": fold_deltas,
        }
    return output


def early_window_diagnostics(
    frame: pd.DataFrame, prediction_columns: Iterable[str], early_window: dict[str, str] | None
) -> dict[str, Any]:
    if early_window is None:
        return {"status": "UNAVAILABLE_FROM_APPROVED_INPUTS", "reason": "input contract has no early_window"}
    try:
        start = pd.to_datetime(early_window["start"], utc=True, errors="raise")
        end = pd.to_datetime(early_window["end"], utc=True, errors="raise")
    except (KeyError, TypeError, ValueError):
        return {"status": "UNAVAILABLE_FROM_APPROVED_INPUTS", "reason": "invalid early_window contract"}
    if not start < end:
        return {"status": "UNAVAILABLE_FROM_APPROVED_INPUTS", "reason": "empty or reversed early_window"}
    missing = sorted(set(prediction_columns) - set(frame.columns))
    if missing:
        return {
            "status": "UNAVAILABLE_FROM_APPROVED_INPUTS",
            "reason": f"required prediction columns are absent: {missing}",
        }
    segments = {
        "early_window": (frame["origin_timestamp"] >= start) & (frame["origin_timestamp"] < end),
        "remaining": (frame["origin_timestamp"] < start) | (frame["origin_timestamp"] >= end),
    }
    if not segments["early_window"].any():
        return {
            "status": "UNAVAILABLE_FROM_APPROVED_INPUTS",
            "reason": "approved OOF has no rows in configured early_window",
        }
    output: dict[str, Any] = {"status": "available", "window": {"start": str(start), "end": str(end)}}
    outer_fold_early_sse: dict[str, Any] = {}
    for column in prediction_columns:
        output[column] = {}
        outer_fold_early_sse[column] = {}
        for horizon in HORIZONS:
            rows = frame.loc[frame["horizon"] == horizon]
            total_sse = float(np.square(rows["y_true"] - rows[column]).sum())
            output[column][f"h{horizon}"] = {}
            outer_fold_early_sse[column][f"h{horizon}"] = {}
            for name, mask in segments.items():
                segment = rows.loc[mask.loc[rows.index]]
                sse = float(np.square(segment["y_true"] - segment[column]).sum())
                output[column][f"h{horizon}"][name] = {
                    "rows": int(len(segment)),
                    "sse": sse,
                    "rmse": _rmse(segment["y_true"], segment[column]),
                    "share_total_horizon_sse": None if total_sse == 0 else sse / total_sse,
                }
            for fold, fold_rows in rows.groupby("fold_id", sort=True):
                fold_early = fold_rows.loc[segments["early_window"].loc[fold_rows.index]]
                fold_total_sse = float(np.square(fold_rows["y_true"] - fold_rows[column]).sum())
                fold_early_sse = float(np.square(fold_early["y_true"] - fold_early[column]).sum())
                outer_fold_early_sse[column][f"h{horizon}"][str(fold)] = {
                    "early_window_rows": int(len(fold_early)),
                    "early_window_sse": fold_early_sse,
                    "share_of_fold_horizon_sse": None
                    if fold_total_sse == 0
                    else fold_early_sse / fold_total_sse,
                }
    output["outer_fold_early_sse"] = outer_fold_early_sse
    return output


def write_report(
    output_dir: str | Path,
    *,
    manifest: dict[str, Any],
    diagnostics: dict[str, Any],
    metrics: dict[str, Any],
    policy_log: dict[str, Any],
    bootstrap: dict[str, Any],
    early: dict[str, Any],
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "snapshot_manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, sort_keys=True), encoding="utf-8")
    (output / "diagnostics.json").write_text(json.dumps(_json_safe(diagnostics), indent=2, sort_keys=True), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2, sort_keys=True), encoding="utf-8")
    (output / "outer_policy_log.json").write_text(json.dumps(_json_safe(policy_log), indent=2, sort_keys=True), encoding="utf-8")
    (output / "county_bootstrap.json").write_text(json.dumps(_json_safe(bootstrap), indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# OOF Post-Processing Final Report",
        "",
        "This report is generated only from the explicitly approved OOF export. All policy-fitting, strategy selection, reconciliation fitting, and lambda selection occurred inside the outer county-fold evaluation.",
        "",
        "## A. Baseline and clipping audit",
        "",
        f"- Rows: {diagnostics['baseline']['rows']}",
        f"- Entities: {diagnostics['baseline']['unique_entities']}",
        "- `PERSISTENCE_BASELINE = UNAVAILABLE_FROM_APPROVED_INPUTS`" if diagnostics.get("persistence") is None else "- Persistence baseline supplied by approved input.",
        "",
        "## Held-out RMSE",
        "",
        "| prediction | h1 | h6 | h24 | h48 | pooled |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for column, values in metrics.items():
        horizon = values["per_horizon_rmse"]
        lines.append(
            f"| {column} | {horizon['h1']:.6f} | {horizon['h6']:.6f} | {horizon['h24']:.6f} | {horizon['h48']:.6f} | {values['pooled_rmse']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## B–D. Nested policy evidence",
            "",
            "Fold-specific strategy choices, simplex weights, tau reconciliation weights, and lambda selections are in `outer_policy_log.json`. These are diagnostic held-out evidence, not production-fit weights.",
        ]
    )
    if "pred_selective_tau" in metrics:
        selective = diagnostics["selective_tau"]
        comparison = metrics["pred_selective_tau"]["comparison_vs_clipped_current_ensemble"]
        stable = all(values["stable_across_outer_folds"] for values in selective.values())
        lines.extend(
            [
                "",
                "## Selective current-ensemble vs learned tau",
                "",
                "| outer fold | h1 | h6 | h24 | h48 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for outer_fold, log in policy_log.items():
            choices = log["selective_tau"]["per_horizon_selection"]
            lines.append(
                f"| {outer_fold} | {choices['h1']['selected_policy']} | "
                f"{choices['h6']['selected_policy']} | {choices['h24']['selected_policy']} | "
                f"{choices['h48']['selected_policy']} |"
            )
        lines.extend(
            [
                "",
                "| horizon | held-out delta RMSE vs clipped current ensemble |",
                "| --- | ---: |",
            ]
        )
        for horizon in HORIZONS:
            delta = comparison["per_horizon"][f"h{horizon}"]["delta_rmse"]
            lines.append(f"| h{horizon} | {delta:.6f} |")
        lines.append(f"- Pooled held-out delta RMSE: {comparison['pooled_delta_rmse']:.6f}")
        fold_ids = list(next(iter(comparison["per_horizon"].values()))["fold_delta_rmse"])
        lines.extend(
            [
                "",
                "| horizon | " + " | ".join(f"fold {fold}" for fold in fold_ids) + " |",
                "| --- | " + " | ".join("---:" for _ in fold_ids) + " |",
            ]
        )
        for horizon in HORIZONS:
            fold_delta = comparison["per_horizon"][f"h{horizon}"]["fold_delta_rmse"]
            lines.append(
                f"| h{horizon} | " + " | ".join(f"{fold_delta[fold]:.6f}" for fold in fold_ids) + " |"
            )
        selective_bootstrap = bootstrap["pred_selective_tau"]
        lines.extend(
            [
                "",
                "| horizon | bootstrap mean ΔRMSE | 95% interval | fraction improved |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for horizon in HORIZONS:
            values = selective_bootstrap[f"h{horizon}"]
            lines.append(
                f"| h{horizon} | {values['mean_delta_rmse']:.6f} | "
                f"[{values['p2_5_delta_rmse']:.6f}, {values['p97_5_delta_rmse']:.6f}] | "
                f"{values['fraction_improved']:.3f} |"
            )
        if not stable:
            lines.append(
                "- `SELECTIVE_TAU = REJECTED`: at least one horizon flips policy across outer folds; retain the simpler clipped current ensemble."
            )
        else:
            lines.append(
                "- `SELECTIVE_TAU = REVIEW_REQUIRED`: selector stability passes; accept only if h1/h6 repeat held-out benefit, h24/h48 avoid material regression, pooled RMSE improves, and the county bootstrap supports the gain."
            )
    lines.extend(
        [
            "",
            "## E. Early-window diagnostics",
            "",
            f"Status: `{early['status']}`.",
        ]
    )
    if early["status"] == "available":
        lines.extend(
            [
                "",
                "| prediction | horizon | early rows | early SSE | early RMSE | early % horizon SSE | non-early rows | non-early SSE | non-early RMSE |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for column in (
            "pred_et",
            "pred_lgbm",
            "pred_catboost",
            "pred_current_ensemble",
            "pred_tau_equal_current",
            "pred_tau_learned_current",
        ):
            for horizon in HORIZONS:
                values = early[column][f"h{horizon}"]
                early_values = values["early_window"]
                remaining = values["remaining"]
                share = early_values["share_total_horizon_sse"]
                share_text = "N/A" if share is None else f"{share:.6f}"
                lines.append(
                    f"| {column} | h{horizon} | {early_values['rows']} | {early_values['sse']:.6f} | "
                    f"{early_values['rmse']:.6f} | {share_text} | "
                    f"{remaining['rows']} | {remaining['sse']:.6f} | {remaining['rmse']:.6f} |"
                )
        lines.extend(
            [
                "",
                "Outer-fold early-window SSE concentrations are in `diagnostics.json` under `early_window.outer_fold_early_sse`.",
            ]
        )
    else:
        lines.extend(["", f"Reason: {early['reason']}."])
    lines.extend(
        [
            "",
            "## F. County bootstrap",
            "",
            "Bootstrap summaries compare each serious post-processing candidate with the clipped current ensemble and resample whole entities only. See `county_bootstrap.json`.",
            "",
            "## G. Freeze gate",
            "",
            "No production weights are emitted by this evaluation. Freeze one policy family only after reviewing held-out RMSE, fold consistency, bootstrap stability, and complexity. Then use a separate explicit production-refit action on the approved OOF export; never treat full-OOF fit numbers as held-out evidence.",
            "",
            "`RETRAIN_REQUIRED = NO` by default. Revisit only if post-processing is immaterial and approved early-window diagnostics show a shared, multi-fold structural failure.",
        ]
    )
    (output / "OOF_POSTPROCESSING_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
