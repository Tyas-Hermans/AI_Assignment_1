"""Phase B: a small neural network (multi-layer perceptron) written with numpy.

Architecture: inputs -> one hidden layer with ReLU -> linear outputs.

    h = relu(x W1 + b1)          (hidden layer)
    p = h W2 + b2                (one output per region)

Loss: mean squared error, L = mean((p - y)^2) over the batch and the outputs.
Training: mini-batch stochastic gradient descent with momentum, early stopping
on a hold-out set (the best weights seen are kept).

Everything a forecast needs at run time (the weights, the input
standardisation and the order of the regions) is stored in ForecastModel and
saved to one .npz file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


class MLP:
    """One hidden layer (ReLU) and a linear output layer."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator):
        # He initialisation: weights ~ N(0, 2 / fan_in) keep the size of the
        # ReLU activations roughly constant from layer to layer.
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, X: np.ndarray):
        """Return the outputs and the values the backward pass needs."""
        z = X @ self.W1 + self.b1     # hidden pre-activation
        h = np.maximum(z, 0.0)        # ReLU
        p = h @ self.W2 + self.b2     # linear output
        return p, (X, z, h)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    @staticmethod
    def loss(p: np.ndarray, Y: np.ndarray) -> float:
        """Mean squared error over all samples and outputs."""
        return float(np.mean((p - Y) ** 2))

    def backward(self, p: np.ndarray, Y: np.ndarray, cache) -> Dict[str, np.ndarray]:
        """Gradients of the MSE loss with respect to every parameter (chain rule)."""
        X, z, h = cache
        dp = 2.0 * (p - Y) / p.size           # dL/dp for L = mean((p - y)^2)
        dW2 = h.T @ dp                         # p = h W2 + b2
        db2 = dp.sum(axis=0)
        dh = dp @ self.W2.T
        dz = dh * (z > 0)                      # ReLU passes the gradient only where z > 0
        dW1 = X.T @ dz                         # z = X W1 + b1
        db1 = dz.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 32
    learning_rate: float = 0.01
    momentum: float = 0.9
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 20   # stop after this many epochs without hold-out improvement
    seed: int = 0


def train_mlp(X: np.ndarray, Y: np.ndarray, X_hold: np.ndarray, Y_hold: np.ndarray,
              config: TrainConfig):
    """Train with mini-batch SGD + momentum; early stopping on the hold-out set.

    Returns the network with the weights of the best hold-out epoch, and the
    history of (train loss, hold-out loss) per epoch.
    """
    rng = np.random.default_rng(config.seed)
    net = MLP(X.shape[1], config.hidden, Y.shape[1], rng)
    net.b2 = Y.mean(axis=0).copy()   # start from "predict the average", not from 0
    velocity = {k: np.zeros_like(v) for k, v in net.params().items()}

    best_loss = net.loss(net.predict(X_hold), Y_hold)
    best = {k: v.copy() for k, v in net.params().items()}
    best_epoch, history = 0, []
    for epoch in range(1, config.max_epochs + 1):
        order = rng.permutation(len(X))          # a new random order every epoch
        for start in range(0, len(X), config.batch_size):
            batch = order[start:start + config.batch_size]
            p, cache = net.forward(X[batch])
            grads = net.backward(p, Y[batch], cache)
            for k, param in net.params().items():
                velocity[k] = config.momentum * velocity[k] - config.learning_rate * grads[k]
                param += velocity[k]             # in place: updates the network's array
        train_loss = net.loss(net.predict(X), Y)
        hold_loss = net.loss(net.predict(X_hold), Y_hold)
        history.append((train_loss, hold_loss))
        if hold_loss < best_loss:
            best_loss, best_epoch = hold_loss, epoch
            best = {k: v.copy() for k, v in net.params().items()}
        elif epoch - best_epoch >= config.patience:
            break
    for k, v in best.items():
        setattr(net, k, v)
    return net, history, best_epoch


class ForecastModel:
    """The trained network plus its preprocessing: what the planner loads.

    Inputs are standardised with the mean and standard deviation of the
    *training* samples (a feature that never varies gets std 1, so it is not
    divided by zero). Negative outputs are clipped to 0: a count cannot be
    negative.
    """

    def __init__(self, net: MLP, mean: np.ndarray, std: np.ndarray, regions: Sequence[str]):
        self.net, self.mean, self.std, self.regions = net, mean, std, list(regions)

    @staticmethod
    def standardiser(X: np.ndarray):
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        return mean, std

    def __call__(self, x: Sequence[float]) -> List[float]:
        """Forecast for one feature vector (the interface of the reference forecasts)."""
        z = (np.asarray(x, dtype=float) - self.mean) / self.std
        return np.maximum(self.net.predict(z[None, :])[0], 0.0).tolist()

    def save(self, path: str, info: dict) -> None:
        np.savez(path, mean=self.mean, std=self.std, regions=np.array(self.regions),
                 info=np.array(json.dumps(info)), **self.net.params())

    @classmethod
    def load(cls, path: str) -> "ForecastModel":
        data = np.load(path)
        W1, W2 = data["W1"], data["W2"]
        net = MLP(W1.shape[0], W1.shape[1], W2.shape[1], np.random.default_rng(0))
        net.W1, net.b1, net.W2, net.b2 = W1, data["b1"], W2, data["b2"]
        return cls(net, data["mean"], data["std"], [str(r) for r in data["regions"]])
