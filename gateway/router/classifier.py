"""Logistic-regression complexity classifier, in plain numpy.

Why logistic regression: inference is one dot product (~400 multiply-adds, a few microseconds), it
is trivially explainable (each weight says how much a feature pushes toward "frontier"), and with a
good embedding it is a strong baseline for a binary "can a small model answer this?" question.
Training is full-batch gradient descent with L2 regularization on standardized inputs.

A model file records which embedder produced its training vectors. A model trained on one embedder
must never be applied to vectors from another (the dimensions would mean different things), so
the router checks ``embedder`` and otherwise uses a features-only model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    version: str
    embedder: str | None  # e.g. "hashing:384"; None = features-only model

    @property
    def uses_embedding(self) -> bool:
        return self.embedder is not None

    def score(self, x: np.ndarray) -> float:
        z = float(((x - self.mean) / self.std) @ self.weights + self.bias)
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))

    def score_batch(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            weights=self.weights,
            bias=np.array([self.bias]),
            mean=self.mean,
            std=self.std,
            version=np.array([self.version]),
            embedder=np.array([self.embedder or ""]),
        )

    @classmethod
    def load(cls, path: str | Path) -> LogisticModel:
        with np.load(path, allow_pickle=False) as d:
            embedder = str(d["embedder"][0]) or None
            return cls(
                weights=d["weights"].astype(np.float32),
                bias=float(d["bias"][0]),
                mean=d["mean"].astype(np.float32),
                std=d["std"].astype(np.float32),
                version=str(d["version"][0]),
                embedder=embedder,
            )


def train_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    version: str,
    embedder: str | None,
    l2: float = 1e-2,
    lr: float = 0.5,
    epochs: int = 800,
    class_weight_complex: float = 1.0,
) -> LogisticModel:
    """``class_weight_complex`` > 1 penalizes sending a complex prompt to the small model more than
    the reverse, i.e. trades some savings for quality."""
    X = X.astype(np.float64)
    y = y.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xs = (X - mean) / std
    n, d = Xs.shape
    w = np.zeros(d)
    b = 0.0
    sample_w = np.where(y == 1, class_weight_complex, 1.0)
    sample_w = sample_w / sample_w.mean()
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(Xs @ w + b)))
        err = (p - y) * sample_w
        w -= lr * (Xs.T @ err / n + l2 * w)
        b -= lr * err.mean()
    return LogisticModel(
        weights=w.astype(np.float32),
        bias=float(b),
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        version=version,
        embedder=embedder,
    )
