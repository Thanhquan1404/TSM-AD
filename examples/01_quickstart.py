"""Quickstart example demonstrating TSM-AD on synthetic tabular data.

Run:
    python examples/01_quickstart.py
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from tsmad import TSMAD


def make_synthetic_manifold(
    n_train: int = 400,
    n_test_normal: int = 150,
    n_test_anomaly: int = 30,
    n_features: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate correlated low-rank nominal samples plus off-manifold anomalies."""
    rng = np.random.default_rng(seed)

    # Low-dimensional linear manifold embedded in R^{n_features}
    intrinsic_dim = 4
    basis = rng.normal(size=(intrinsic_dim, n_features))

    def sample_nominal(n: int) -> np.ndarray:
        latent = rng.normal(size=(n, intrinsic_dim))
        return latent @ basis + rng.normal(scale=0.15, size=(n, n_features))

    X_train = sample_nominal(n_train)
    X_test_norm = sample_nominal(n_test_normal)
    X_test_anom = sample_nominal(n_test_anomaly) + rng.normal(
        scale=1.2, size=(n_test_anomaly, n_features)
    )

    X_test = np.vstack([X_test_norm, X_test_anom])
    y_test = np.concatenate(
        [np.zeros(n_test_normal, dtype=int), np.ones(n_test_anomaly, dtype=int)]
    )
    return X_train, X_test, y_test


def main() -> None:
    X_train, X_test, y_test = make_synthetic_manifold()

    # Standardize strictly on nominal training data (no test leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit TSM-AD with paper tuning-free defaults
    detector = TSMAD(
        k_neighbors=10,
        gamma=1e-3,
        variance_ratio=0.90,
        metric="binary",
        contamination=0.01,
    )
    detector.fit(X_train_scaled)

    # Continuous scores and calibrated binary predictions
    scores = detector.decision_function(X_test_scaled)
    y_pred, y_proba = detector.predict(X_test_scaled)
    Z_test = detector.transform(X_test_scaled)

    aucroc = roc_auc_score(y_test, scores)
    aucpr = average_precision_score(y_test, scores)

    print(f"Projected subspace shape : {Z_test.shape}")
    print(f"Calibrated threshold     : {detector.threshold:.4f}")
    print(f"Predicted anomalies      : {int(y_pred.sum())} / {len(y_test)}")
    print(f"Probability array shape  : {y_proba.shape}")
    print(f"AUCROC                   : {aucroc:.4f}")
    print(f"AUCPR                    : {aucpr:.4f}")


if __name__ == "__main__":
    main()
