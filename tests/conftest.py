import os

# Native LightGBM/CatBoost/PyTorch libraries can load different OpenMP runtimes in one pytest
# process on macOS. A single thread keeps the synthetic smoke suite deterministic and avoids a
# process-level Conv1d crash without changing production runtime defaults.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pytest

from local_forecast.synthetic import SYNTHETIC_SCHEMA, generate_synthetic_panel


@pytest.fixture(scope="session")
def schema():
    return SYNTHETIC_SCHEMA


@pytest.fixture()
def panel():
    return generate_synthetic_panel(n_entities=12, seed=123)
