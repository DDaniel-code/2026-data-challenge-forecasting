from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Mapping, Sequence

import yaml


@dataclass(frozen=True)
class HistoryTargetReconstruction:
    enabled: bool = False
    component_cols: Sequence[str] = ()
    weights: Sequence[float] = ()
    bias: float = 0.0
    lower_bound: float | None = None
    lags: Sequence[int] = (1, 3, 6, 24, 48)

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_cols", tuple(self.component_cols))
        object.__setattr__(self, "weights", tuple(float(value) for value in self.weights))
        object.__setattr__(self, "lags", tuple(int(value) for value in self.lags))
        if not self.enabled:
            return
        if not self.component_cols:
            raise ValueError("enabled history target reconstruction requires component columns")
        if len(self.component_cols) != len(self.weights):
            raise ValueError("history target reconstruction component and weight counts must match")
        if len(set(self.component_cols)) != len(self.component_cols):
            raise ValueError("history target reconstruction component columns must be unique")
        if any(not isinstance(column, str) or not column for column in self.component_cols):
            raise ValueError("history target reconstruction component columns must be non-empty strings")
        if not all(math.isfinite(value) for value in (*self.weights, float(self.bias))):
            raise ValueError("history target reconstruction weights and bias must be finite")
        if self.lower_bound is not None and not math.isfinite(float(self.lower_bound)):
            raise ValueError("history target reconstruction lower_bound must be finite or null")
        if any(lag < 1 for lag in self.lags) or len(set(self.lags)) != len(self.lags):
            raise ValueError("history target reconstruction lags must be unique positive integers")


@dataclass(frozen=True)
class HistoryLagDerivation:
    source_col: str
    lags: Sequence[int]
    add_missing_indicators: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "lags", tuple(int(value) for value in self.lags))
        if not isinstance(self.source_col, str) or not self.source_col:
            raise ValueError("history lag source_col must be a non-empty string")
        if not self.lags:
            raise ValueError("history lag derivation requires at least one lag")
        if any(lag < 1 for lag in self.lags) or len(set(self.lags)) != len(self.lags):
            raise ValueError("history lag derivation lags must be unique positive integers")


@dataclass(frozen=True)
class ForecastSchema:
    entity_col: str
    time_col: str
    known_future_cols: Sequence[str]
    observed_history_cols: Sequence[str]
    target_col: str
    component_cols: Sequence[str] = ()
    stratify_cols: Sequence[str] = ()
    directional_periods: Mapping[str, float] = field(default_factory=dict)
    thresholds: Sequence[float] = ()
    interactions: Sequence[Sequence[str]] = ()
    prohibited_feature_cols: Sequence[str] = ()
    history_target_reconstruction: HistoryTargetReconstruction | Mapping = field(
        default_factory=HistoryTargetReconstruction
    )
    history_lag_derivations: Sequence[HistoryLagDerivation | Mapping] = ()
    time_is_integer_index: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "known_future_cols", tuple(self.known_future_cols))
        object.__setattr__(self, "observed_history_cols", tuple(self.observed_history_cols))
        object.__setattr__(self, "component_cols", tuple(self.component_cols))
        object.__setattr__(self, "stratify_cols", tuple(self.stratify_cols))
        object.__setattr__(self, "directional_periods", dict(self.directional_periods))
        object.__setattr__(self, "thresholds", tuple(float(value) for value in self.thresholds))
        object.__setattr__(self, "interactions", tuple(tuple(pair) for pair in self.interactions))
        object.__setattr__(self, "prohibited_feature_cols", tuple(self.prohibited_feature_cols))
        reconstruction = self.history_target_reconstruction
        if isinstance(reconstruction, Mapping):
            reconstruction = HistoryTargetReconstruction(**reconstruction)
        if not isinstance(reconstruction, HistoryTargetReconstruction):
            raise TypeError("history_target_reconstruction must be a mapping or configuration object")
        object.__setattr__(self, "history_target_reconstruction", reconstruction)
        lag_derivations = tuple(
            value
            if isinstance(value, HistoryLagDerivation)
            else HistoryLagDerivation(**value)
            if isinstance(value, Mapping)
            else _raise_lag_derivation_type()
            for value in self.history_lag_derivations
        )
        object.__setattr__(self, "history_lag_derivations", lag_derivations)
        names = [self.entity_col, self.time_col, self.target_col]
        if any(not isinstance(x, str) or not x for x in names):
            raise ValueError("entity_col, time_col and target_col must be non-empty strings")
        feature_groups = [self.known_future_cols, self.observed_history_cols, self.component_cols]
        if any(not isinstance(x, str) or not x for group in feature_groups for x in group):
            raise ValueError("schema column lists must contain non-empty strings")
        identifiers = {self.entity_col, self.time_col}
        features = list(self.known_future_cols) + list(self.observed_history_cols)
        if identifiers.intersection(features):
            raise ValueError("identifier and time columns cannot also be model inputs")
        if self.target_col in self.known_future_cols:
            raise ValueError("target column cannot be a known-future input")
        if reconstruction.enabled:
            reconstruction_columns = set(reconstruction.component_cols)
            if reconstruction_columns.intersection({self.entity_col, self.time_col, self.target_col}):
                raise ValueError("reconstruction components cannot be identifier, time, or target columns")
            if reconstruction_columns.intersection(self.known_future_cols):
                raise ValueError("reconstruction components must not be known-future inputs")
        lag_sources = [derivation.source_col for derivation in lag_derivations]
        if len(lag_sources) != len(set(lag_sources)):
            raise ValueError("history lag derivation sources must be unique")
        invalid_lag_sources = sorted(set(lag_sources) - set(self.observed_history_cols))
        if invalid_lag_sources:
            raise ValueError(
                "history lag sources must be configured observed-history inputs: "
                f"{invalid_lag_sources}"
            )
        if len(features) != len(set(features)):
            raise ValueError("known-future and observed-history inputs must be disjoint")
        prohibited_overlap = set(self.prohibited_feature_cols).intersection(features)
        if reconstruction.enabled:
            prohibited_overlap.update(
                set(self.prohibited_feature_cols).intersection(reconstruction.component_cols)
            )
        if prohibited_overlap:
            raise ValueError(
                f"prohibited columns cannot be configured as features: {sorted(prohibited_overlap)}"
            )
        bad_periods = set(self.directional_periods) - set(self.known_future_cols)
        if bad_periods:
            raise ValueError(f"directional columns must be known-future inputs: {sorted(bad_periods)}")
        if any(float(v) <= 0 for v in self.directional_periods.values()):
            raise ValueError("directional periods must be positive")
        for pair in self.interactions:
            if len(pair) != 2 or not set(pair).issubset(self.known_future_cols):
                raise ValueError(f"interaction columns must be known-future inputs: {pair}")

    @property
    def required_columns(self) -> tuple[str, ...]:
        reconstruction_cols = (
            self.history_target_reconstruction.component_cols
            if self.history_target_reconstruction.enabled
            else ()
        )
        ordered = (
            self.entity_col,
            self.time_col,
            *self.known_future_cols,
            *self.observed_history_cols,
            self.target_col,
            *self.component_cols,
            *self.stratify_cols,
            *reconstruction_cols,
        )
        return tuple(dict.fromkeys(ordered))

    @property
    def inference_required_columns(self) -> tuple[str, ...]:
        reconstruction_cols = (
            self.history_target_reconstruction.component_cols
            if self.history_target_reconstruction.enabled
            else ()
        )
        ordered = (
            self.entity_col,
            self.time_col,
            *self.known_future_cols,
            *self.observed_history_cols,
            *reconstruction_cols,
        )
        return tuple(dict.fromkeys(ordered))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ForecastSchema":
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("schema YAML must contain a mapping")
        if any(_contains_placeholder(value) for value in payload.values()):
            raise ValueError("schema still contains CHANGE_ME placeholders")
        return cls(**payload)

    def to_dict(self) -> dict:
        result = asdict(self)
        for key in (
            "known_future_cols",
            "observed_history_cols",
            "component_cols",
            "stratify_cols",
            "thresholds",
            "interactions",
            "prohibited_feature_cols",
        ):
            result[key] = list(result[key])
        result["interactions"] = [list(pair) for pair in self.interactions]
        reconstruction = result["history_target_reconstruction"]
        reconstruction["component_cols"] = list(reconstruction["component_cols"])
        reconstruction["weights"] = list(reconstruction["weights"])
        reconstruction["lags"] = list(reconstruction["lags"])
        result["history_lag_derivations"] = [
            {
                "source_col": derivation.source_col,
                "lags": list(derivation.lags),
                "add_missing_indicators": derivation.add_missing_indicators,
            }
            for derivation in self.history_lag_derivations
        ]
        return result


def _raise_lag_derivation_type():
    raise TypeError("history_lag_derivations entries must be mappings or configuration objects")


def _contains_placeholder(value: object) -> bool:
    if isinstance(value, str):
        return "CHANGE_ME" in value
    if isinstance(value, Mapping):
        return any(_contains_placeholder(k) or _contains_placeholder(v) for k, v in value.items())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_placeholder(v) for v in value)
    return False
