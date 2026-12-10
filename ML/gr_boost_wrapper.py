import numpy as np
from numpy.typing import NDArray


class MultiOutputWrapper:
    def __init__(self, models: list, thresholds: NDArray[np.floating] | None = None):
        if len(models) != 5:
            raise ValueError(f"Expected 5 models; got {len(models)}")
        self.models = models
        self.thresholds = (
            np.full(5, 0.5)
            if thresholds is None
            else np.asarray(thresholds, dtype=float)
        )

    def predict_proba(self, X) -> NDArray[np.floating]:
        X = np.asarray(X)
        return np.stack([m.predict_proba(X)[:, 1] for m in self.models], axis=1)

    def predict(self, X) -> NDArray[np.int_]:
        return (self.predict_proba(X) >= self.thresholds).astype(int)
