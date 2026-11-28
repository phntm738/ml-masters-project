from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class BaselineClassifier(BaseEstimator, ClassifierMixin):
    """
    Multi-label baseline that predicts each class with its training frequency.

    predict_proba -> constant score equal to the class base rate (per column).
    predict       -> independent Bernoulli sampling at those base rates,
                     or a hard threshold (majority rule) if random_state is None
                     and threshold_mode='majority'.
    """

    def __init__(self, random_state: int | None = 42, threshold_mode: str = "sample"):
        self.random_state = random_state
        self.threshold_mode = threshold_mode  # 'sample' | 'majority'

    def fit(self, X, y: NDArray[np.int_]) -> BaselineClassifier:
        y = np.asarray(y, dtype=int)
        if y.ndim != 2:
            raise ValueError(f"y must be 2D (n, n_classes); got {y.shape}")
        self.classes_ = np.arange(y.shape[1])
        self.base_rates_ = y.mean(axis=0)  # shape (n_classes,)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else None
        return self

    def predict_proba(self, X) -> NDArray[np.floating]:
        check_is_fitted(self, "base_rates_")
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        # Constant score = base rate for every sample -> AUROC will be 0.5
        return np.tile(self.base_rates_, (n, 1))

    def predict(self, X) -> NDArray[np.int_]:
        check_is_fitted(self, "base_rates_")
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        if self.threshold_mode == "majority":
            # 1 if base rate > 0.5 else 0 (degenerate on PTB-XL -> all zeros)
            return np.tile((self.base_rates_ > 0.5).astype(int), (n, 1))
        # 'sample': independent Bernoulli draws at base rates
        rng = np.random.default_rng(self.random_state)
        return (rng.random((n, len(self.base_rates_))) < self.base_rates_).astype(int)
