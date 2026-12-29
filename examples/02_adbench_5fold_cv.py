"""Paper-style leakage-free 5-fold stratified one-class CV evaluation for TSM-AD.

Demonstrates the exact one-class protocol used in the TSM-AD paper:
- 5-fold stratified cross-validation preserving anomaly ratio.
- Training folds contain strictly normal observations (y == 0).
- StandardScaler is fit strictly on each nominal training fold.
- Evaluates threshold-independent AUCROC and AUCPR.

Run on built-in synthetic benchmark:
    python examples/02_adbench_5fold_cv.py

Run on an ADBench .npz dataset (containing keys 'X' and 'y'):
    python examples/02_adbench_5fold_cv.py --npz path/to/6_cardio.npz
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from tsmad import TSMAD


def load_dataset(npz_path: str | None, seed: int = 42) -> tuple[np.ndarray, np.ndarray, str]:
    """Load an ADBench .npz dataset or generate a synthetic tabular benchmark."""
    if npz_path is not None:
        data = np.load(npz_path, allow_pickle=True)
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=int).ravel()
        return X, y, npz_path

    rng = np.random.default_rng(seed)
    n_normal, n_anom, n_features = 900, 100, 16
    latent_dim = 5
    W = rng.normal(size=(latent_dim, n_features))

    X_norm = rng.normal(size=(n_normal, latent_dim)) @ W + rng.normal(
        scale=0.2, size=(n_normal, n_features)
    )
    # Dependency anomalies: break feature correlations by shuffling columns independently
    X_anom = rng.normal(size=(n_anom, latent_dim)) @ W + rng.normal(
        scale=0.2, size=(n_anom, n_features)
    )
    for col in range(n_features):
        rng.shuffle(X_anom[:, col])

    X = np.vstack([X_norm, X_anom])
    y = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_anom, dtype=int)])
    return X, y, "synthetic_dependency_benchmark"


def evaluate_5fold_one_class(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Run leakage-free 5-fold stratified one-class cross-validation."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    roc_scores: list[float] = []
    pr_scores: list[float] = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        # One-class protocol: train strictly on normal samples
        X_train_normal = X[train_idx][y[train_idx] == 0]
        X_test = X[test_idx]
        y_test = y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_normal)
        X_test_scaled = scaler.transform(X_test)

        model = TSMAD(
            k_neighbors=10,
            gamma=1e-3,
            variance_ratio=0.90,
            metric="binary",
            contamination=0.01,
        )
        model.fit(X_train_scaled)
        scores = model.decision_function(X_test_scaled)

        roc = float(roc_auc_score(y_test, scores))
        pr = float(average_precision_score(y_test, scores))
        roc_scores.append(roc)
        pr_scores.append(pr)
        print(f"Fold {fold_idx}: AUCROC={roc:.4f}, AUCPR={pr:.4f} (n_train={len(X_train_normal)})")

    return roc_scores, pr_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="5-fold one-class evaluation of TSM-AD.")
    parser.add_argument(
        "--npz",
        type=str,
        default=None,
        help="Optional path to an ADBench .npz dataset file with 'X' and 'y' arrays.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified splits.")
    args = parser.parse_args()

    X, y, name = load_dataset(args.npz, seed=args.seed)
    print(f"Dataset: {name} | shape={X.shape} | anomaly_rate={y.mean():.2%}")

    roc_scores, pr_scores = evaluate_5fold_one_class(X, y, n_splits=5, seed=args.seed)
    print("-" * 55)
    print(f"Mean AUCROC : {np.mean(roc_scores):.4f} +/- {np.std(roc_scores):.4f}")
    print(f"Mean AUCPR  : {np.mean(pr_scores):.4f} +/- {np.std(pr_scores):.4f}")


if __name__ == "__main__":
    main()
