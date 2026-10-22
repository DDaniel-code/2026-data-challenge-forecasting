import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

from local_forecast.models.hurdle import HurdleRegressor


def test_hurdle_prediction_is_probability_times_nonnegative_magnitude():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 4))
    y = np.maximum(0, X[:, 0] + rng.normal(scale=0.2, size=80))
    model = HurdleRegressor(
        threshold=0.05,
        classifier=RandomForestClassifier(n_estimators=10, random_state=1),
        regressor=ExtraTreesRegressor(n_estimators=10, random_state=1),
    ).fit(X, y)
    prediction = model.predict(X[:6])
    assert prediction.shape == (6,)
    assert np.all(prediction >= 0)

