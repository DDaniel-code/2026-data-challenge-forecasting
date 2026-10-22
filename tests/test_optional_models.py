import numpy as np
import pytest


def _toy_regression():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(48, 5))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.05, size=48)
    return X, y


def test_lightgbm_synthetic_smoke_when_installed():
    pytest.importorskip("lightgbm")
    from local_forecast.models.lightgbm_model import LightGBMPanelRegressor

    X, y = _toy_regression()
    model = LightGBMPanelRegressor(n_estimators=12, num_leaves=7, n_jobs=2).fit(X, y)
    assert np.isfinite(model.predict(X[:4])).all()


def test_catboost_synthetic_smoke_when_installed():
    pytest.importorskip("catboost")
    from local_forecast.models.catboost_model import CatBoostPanelRegressor

    X, y = _toy_regression()
    model = CatBoostPanelRegressor(iterations=12, depth=3, thread_count=2).fit(X, y)
    assert np.isfinite(model.predict(X[:4])).all()


@pytest.mark.parametrize("architecture", ["tcn", "gru"])
def test_torch_trajectory_models_on_selected_device_when_installed(architecture):
    torch = pytest.importorskip("torch")
    from local_forecast.models.gru import build_gru
    from local_forecast.models.tcn import build_tcn
    from local_forecast.utils.device import select_device

    builder = {"tcn": build_tcn, "gru": build_gru}[architecture]
    model = builder(2, 3, hidden_dim=16, dropout=0.1)
    assert sum(parameter.numel() for parameter in model.parameters()) < 1_000_000
    device = select_device()
    assert str(device) in {"cpu", "mps"}
    if torch.backends.mps.is_available():
        assert str(device) == "mps"
    model = model.to(device)
    history = torch.randn(4, 72, 2, device=device)
    future = torch.randn(4, 144, 3, device=device)
    prediction = model(history, future)
    loss = prediction.square().mean()
    loss.backward()
    assert tuple(prediction.shape) == (4, 144)


def test_torch_cpu_fallback_when_forced(monkeypatch):
    torch = pytest.importorskip("torch")
    from local_forecast.utils.device import select_device

    monkeypatch.setenv("LOCAL_FORECAST_FORCE_CPU", "1")
    assert select_device() == torch.device("cpu")
