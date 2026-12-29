"""Base detector interface for TSM-AD."""

from __future__ import annotations

from typing import Any


class BaseDetector:
    """Minimal detector interface for standalone one-class anomaly detectors."""

    def fit(self, X_train: Any) -> "BaseDetector":
        raise NotImplementedError

    def decision_function(self, X: Any) -> Any:
        raise NotImplementedError

    def predict(self, X: Any) -> Any:
        raise NotImplementedError
