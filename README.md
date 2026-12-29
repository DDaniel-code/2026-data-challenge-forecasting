# 2026 INFORMS Data Challenge — Leakage-Safe Multi-Horizon Forecasting

This repository contains the public implementation of an entity-level, multi-horizon forecasting
solution developed for a 2026 data challenge. It forecasts a non-negative target at multiple lead
times while enforcing a strict information boundary between observed target-side history and the
future prediction window.

![Multi-horizon forecasting on one page: a validated entity panel, history features and future covariates, three tree models, and a frozen per-horizon blend clipped at zero](docs/overview.svg)

## Problem

The forecasting task is a grouped hourly panel problem. For each entity and forecast origin, the
system predicts the target at horizons 1, 6, 24, and 48. The design assumes that target-side
history is available only up to an observation cutoff, while approved exogenous covariates may be
known at future target timestamps.

The repository includes implementation code, synthetic tests, example configurations, and the
frozen non-sensitive model design. It intentionally excludes challenge data, data-schema mappings,
predictions, outcome metrics, OOF artifacts, and private run outputs.

## Approach

The solution combines three complementary tree-based model families:

- Extra Trees
- LightGBM
- CatBoost

I constructed features from observed history, target-time exogenous covariates, and temporal
origin/horizon descriptors. Entity-disjoint folds separate development and evaluation entities.
The production design uses fixed per-horizon formulations and blend weights; it performs no
cross-validation, tuning, model reselection, or post-processing optimization at inference time.
The final physical constraint is a lower-bound projection:

~~~text
prediction = max(ensemble_prediction, 0)
~~~

## System architecture

The drawing at the top is the short version; this one shows every part.

![System architecture: a validated panel, leakage-safe features, three tree models and a frozen per-horizon blend](docs/architecture.svg)

Solid arrows are the inference path: a validated panel, three groups of features built only from what is known at the
forecast origin, three tree models, and a per-horizon blend whose weights are fixed before inference. The dashed part
is used in development only: entity-disjoint folds give out-of-fold predictions, and blend weights are fitted on those.

## Frozen modeling parameters

| Component | Frozen setting |
| --- | --- |
| Random seed | 42 |
| History window | 72 hours |
| Forecast-origin window | 144 hours |
| Horizons | 1, 6, 24, 48 |
| Extra Trees | 180 estimators, max depth 12, min leaf 2, max features 0.8 |
| LightGBM | 300 estimators, learning rate 0.04, 31 leaves |
| CatBoost | 300 iterations, depth 6, learning rate 0.04 |
| Final constraint | Lower-bound clip at 0 |

The exact non-sensitive frozen model-design configuration is available in
[configs/submission_production.yaml](configs/submission_production.yaml).

## Repository layout

~~~text
src/local_forecast/   Core feature, validation, model, ensemble, and production modules
scripts/              Synthetic-data generation and validation entry points
tests/                Synthetic leakage, split, feature, model, and reproducibility tests
configs/              Public example configurations and frozen model-design configuration
~~~

## Quick start

Requires Python 3.14.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,gbdt]"

python scripts/generate_synthetic.py --output synthetic_panel.csv --entities 24 --seed 42
python scripts/validate_pipeline.py
pytest -q
~~~

The synthetic commands do not use challenge data. To adapt the framework to a permitted dataset,
create a local schema from the public example configuration and keep the resulting dataset-specific
mapping outside version control. Dataset-specific replay, submission formatting, predictions, and
evaluation results are intentionally not part of this public release.

## Reproducibility and safety

- Entity-disjoint validation is mandatory.
- Feature construction enforces the observation cutoff.
- Tests cover temporal leakage, target leakage, future covariates, horizon mapping, and
  train/test separation.
- No data files, local schemas, model checkpoints, predictions, or run artifacts are tracked.

## References

- Geurts, Ernst, and Wehenkel. *Extremely Randomized Trees*. Machine Learning, 2006.
- Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017.
- Prokhorenkova et al. *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS, 2018.
