import numpy as np
import pytest

from shadowing import PathShadowing, PredictionContext


@pytest.mark.parametrize("proba_name", ["softmax", "uniform"])
def test_predict_from_paths_weights(proba_name):
    model = PathShadowing(
        embedding=None, distance=None, dataset=np.empty(0),
        context=PredictionContext(horizon=1),
    )
    distances = np.array([[0., 0.2], [0.2, 0.], [0.1, 0.1]])
    paths = np.array([[[[0., 10.]], [[0., 30.]]]] * len(distances))

    mean, std = model.predict_from_paths(
        distances, paths, lambda x: x[:, :, 0, :], proba_name, eta=0.1
    )

    # A distance of 0.2 at eta 0.1 has relative weight exp(-2).
    near = 1 / (1 + np.exp(-2)) if proba_name == "softmax" else 0.5
    p = np.array([near, 1 - near, 0.5])
    np.testing.assert_allclose(mean, (10 * p + 30 * (1 - p))[:, None])
    np.testing.assert_allclose(std, (20 * np.sqrt(p * (1 - p)))[:, None])
