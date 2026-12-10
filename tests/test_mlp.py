"""Tests for the numpy MLP and the training script (Phase B, step B2)."""

import json

import numpy as np
import pytest

from ers.mlp import MLP, ForecastModel, TrainConfig, train_mlp


def _numeric_gradient(net, name, X, Y, eps=1e-6):
    """Central differences: (L(w + eps) - L(w - eps)) / (2 eps), one weight at a time."""
    param = net.params()[name]
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        old = param[idx]
        param[idx] = old + eps
        up = net.loss(net.predict(X), Y)
        param[idx] = old - eps
        down = net.loss(net.predict(X), Y)
        param[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


def test_backward_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    net = MLP(4, 5, 3, rng)
    net.b1 += 0.1  # move pre-activations away from exactly 0, where ReLU has a kink
    X, Y = rng.normal(size=(7, 4)), rng.normal(size=(7, 3))
    p, cache = net.forward(X)
    grads = net.backward(p, Y, cache)
    for name in ("W1", "b1", "W2", "b2"):
        numeric = _numeric_gradient(net, name, X, Y)
        assert np.allclose(grads[name], numeric, rtol=1e-5, atol=1e-8), name


def _linear_task(n, rng):
    X = rng.normal(size=(n, 3))
    Y = np.stack([2 * X[:, 0] - X[:, 1] + 3, X[:, 2]], axis=1)
    return X, Y


def test_training_learns_a_simple_function():
    rng = np.random.default_rng(2)
    X, Y = _linear_task(400, rng)
    X_hold, Y_hold = _linear_task(100, rng)
    net, history, best_epoch = train_mlp(X, Y, X_hold, Y_hold,
                                         TrainConfig(hidden=16, max_epochs=200, seed=0))
    # "Always predict the mean" has an MSE of about 1.8 here; the network must do far better.
    assert net.loss(net.predict(X_hold), Y_hold) < 0.05
    assert history[-1][0] < history[0][0]


def test_early_stopping_keeps_the_best_hold_out_weights():
    rng = np.random.default_rng(3)
    X, Y = _linear_task(60, rng)
    X_hold = rng.normal(size=(30, 3))
    Y_hold = rng.normal(size=(30, 2))       # noise: hold-out loss soon stops improving
    net, history, best_epoch = train_mlp(X, Y, X_hold, Y_hold,
                                         TrainConfig(hidden=16, max_epochs=300, patience=5, seed=0))
    hold = [h[1] for h in history]
    assert len(history) < 300                       # it stopped early
    assert len(history) - best_epoch == 5           # exactly `patience` epochs after the best
    assert best_epoch == int(np.argmin(hold)) + 1
    assert net.loss(net.predict(X_hold), Y_hold) == pytest.approx(min(hold))


def test_same_seed_same_weights():
    rng = np.random.default_rng(4)
    X, Y = _linear_task(50, rng)
    config = TrainConfig(hidden=8, max_epochs=5, seed=7)
    a = train_mlp(X, Y, X, Y, config)[0]
    b = train_mlp(X, Y, X, Y, config)[0]
    c = train_mlp(X, Y, X, Y, TrainConfig(hidden=8, max_epochs=5, seed=8))[0]
    assert all(np.array_equal(a.params()[k], b.params()[k]) for k in a.params())
    assert not np.array_equal(a.W1, c.W1)


def test_standardiser_and_clipping():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, std = ForecastModel.standardiser(X)
    assert mean.tolist() == [2.0, 5.0]
    assert std.tolist() == [1.0, 1.0]                # the constant column gets std 1, not 0
    net = MLP(2, 3, 2, np.random.default_rng(0))
    net.W2[:] = 0.0
    net.b2[:] = [-1.5, 2.5]                          # the network outputs a negative count
    assert ForecastModel(net, mean, std, ["H1", "P1"])([0.0, 0.0]) == [0.0, 2.5]


def test_save_and_load_give_the_same_forecast(tmp_path):
    net = MLP(3, 4, 2, np.random.default_rng(5))
    model = ForecastModel(net, np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.5, 2.0]), ["H1", "P1"])
    path = str(tmp_path / "m.npz")
    model.save(path, {"note": "test"})
    loaded = ForecastModel.load(path)
    x = [0.3, -1.0, 4.0]
    assert loaded(x) == model(x)
    assert loaded.regions == ["H1", "P1"]


def test_train_forecast_script_end_to_end(tmp_path):
    import train_forecast
    code = train_forecast.main(["train_forecast.py", "--train-days", "2", "--holdout-days", "1",
                                "--validation-days", "1", "--hidden", "4", "8",
                                "--out", str(tmp_path)])
    assert code == 0
    info = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert [t["hidden"] for t in info["trials"]] == [4, 8]
    chosen = min(info["trials"], key=lambda t: t["holdout_mse"])["hidden"]
    assert info["chosen"]["hidden"] == chosen       # the size with the lowest hold-out loss
    assert set(info["validation_errors"]) == {"mlp", "last_hour", "time_of_day_average"}
    model = ForecastModel.load(str(tmp_path / "forecast.npz"))
    assert len(model.regions) == 9 and len(model([0.0] * 28)) == 9
