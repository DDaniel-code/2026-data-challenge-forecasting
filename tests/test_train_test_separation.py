import numpy as np

from local_forecast.config import load_run_config
from local_forecast.synthetic import SYNTHETIC_SCHEMA, generate_synthetic_panel
from local_forecast.workflows import fit_model_bundle, predict_model_bundle


def test_fitted_bundle_predicts_target_free_unseen_entities():
    train = generate_synthetic_panel(n_entities=8, seed=11)
    test = generate_synthetic_panel(n_entities=3, seed=22)
    test["entity_id"] = "new_" + test["entity_id"]
    test = test.drop(columns=["target", "component_a", "component_b", "group"])
    future = test.groupby("entity_id").cumcount() >= 72
    test.loc[future, ["response", "auxiliary"]] = np.nan
    config = load_run_config("configs/base.example.yaml")
    bundle = fit_model_bundle(train, SYNTHETIC_SCHEMA, config, model_name="ridge", smoke=True)
    predictions = predict_model_bundle(test, bundle)
    assert set(train["entity_id"]).isdisjoint(test["entity_id"])
    assert len(predictions) == 3 * 144
    assert np.isfinite(predictions["prediction"]).all()
    assert "target" not in predictions

