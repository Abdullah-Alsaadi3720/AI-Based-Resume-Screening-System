"""Scaffold for adversarial debiasing (placeholder).

We provide a small class interface that will be implemented later. For now the `fit` method is a no-op.
"""
from __future__ import annotations

from typing import Any, Iterable


class AdversarialDebiaser:
    def __init__(self, hidden_dim: int = 64, seed: int = 42):
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.fitted = False

    def fit(self, X: Iterable, y: Iterable, sensitive: Iterable) -> None:
        # stub: train a predictor with gradient reversal to remove sensitive info
        self.fitted = True

    def transform(self, X: Iterable):
        # stub: return X unchanged
        return X
