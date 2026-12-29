"""Latent spectral manifold projection and score separation diagnostic for TSM-AD.

Demonstrates how TSM-AD's spectral projection Z = X @ Theta sharpens anomaly
separation under irrelevant noise features compared with raw standardized space.
Optionally saves a 2D PCA comparison figure if matplotlib is installed and --save is passed.

Run:
    python examples/03_latent_space_viz.py
    python examples/03_latent_space_viz.py --save latent_separation.png
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from tsmad import TSMAD


def make_noisy_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 2D manifold corrupted by 50% irrelevant uniform noise dimensions."""
    rng = np.random.default_rng(seed)
    n_train, n_test_norm, n_test_anom = 500, 200, 40

    def sample_signal(n: int) -> np.ndarray:
        t = rng.uniform(0.0, 2.0 * np.pi, size=n)
        x1 = np.cos(t) + rng.normal(scale=0.08, size=n)
        x2 = np.sin(t) + rng.normal(scale=0.08, size=n)
        x3 = 0.5 * x1 - 0.5 * x2 + rng.normal(scale=0.08, size=n)
        x4 = 0.3 * x1 + 0.7 * x2 + rng.normal(scale=0.08, size=n)
        return np.column_stack([x1, x2, x3, x4])

    X_train_sig = sample_signal(n_train)
    X_test_norm_sig = sample_signal(n_test_norm)
    X_test_anom_sig = rng.uniform(-1.5, 1.5, size=(n_test_anom, 4))

    # Append 4 irrelevant pure-noise features (50% irrelevant feature ratio)
    X_train = np.hstack([X_train_sig, rng.normal(scale=2.0, size=(n_train, 4))])
    X_test_norm = np.hstack([X_test_norm_sig, rng.normal(scale=2.0, size=(n_test_norm, 4))])
    X_test_anom = np.hstack([X_test_anom_sig, rng.normal(scale=2.0, size=(n_test_anom, 4))])

    X_test = np.vstack([X_test_norm, X_test_anom])
    y_test = np.concatenate([np.zeros(n_test_norm, dtype=int), np.ones(n_test_anom, dtype=int)])
    return X_train, X_test, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect TSM-AD spectral latent geometry.")
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional output PNG path for PCA+2 raw vs spectral subspace comparison.",
    )
    args = parser.parse_args()

    X_train, X_test, y_test = make_noisy_dataset()
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Raw 1-NN Euclidean baseline for comparison
    nn_raw = NearestNeighbors(n_neighbors=1).fit(X_train_s)
    raw_scores = nn_raw.kneighbors(X_test_s, return_distance=True)[0].ravel()

    # TSM-AD spectral projection + Local Tangent-Plane PCA scoring
    model = TSMAD(k_neighbors=10, gamma=1e-3, variance_ratio=0.90, metric="binary")
    model.fit(X_train_s)
    tsmad_scores = model.decision_function(X_test_s)

    Z_train = model.transform(X_train_s)
    Z_test = model.transform(X_test_s)

    print(
        f"Raw 1-NN Euclidean | AUCROC={roc_auc_score(y_test, raw_scores):.4f} | "
        f"AUCPR={average_precision_score(y_test, raw_scores):.4f}"
    )
    print(
        f"TSM-AD             | AUCROC={roc_auc_score(y_test, tsmad_scores):.4f} | "
        f"AUCPR={average_precision_score(y_test, tsmad_scores):.4f}"
    )

    pca_raw = PCA(n_components=2, random_state=42).fit(X_train_s)
    pca_lat = PCA(n_components=2, random_state=42).fit(Z_train)
    X_test_2d = pca_raw.transform(X_test_s)
    Z_test_2d = pca_lat.transform(Z_test)
    print(
        f"PCA+2 explained variance | Raw: {pca_raw.explained_variance_ratio_.sum():.3f} | "
        f"TSM-AD latent: {pca_lat.explained_variance_ratio_.sum():.3f}"
    )

    if args.save is not None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not installed; install with `pip install -e '.[viz]'` to plot.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, coords, title in [
            (axes[0], X_test_2d, "Raw Standardized Space (PCA-2D)"),
            (axes[1], Z_test_2d, "TSM-AD Spectral Subspace (PCA-2D)"),
        ]:
            ax.scatter(
                coords[y_test == 0, 0],
                coords[y_test == 0, 1],
                s=18,
                alpha=0.6,
                label="Normal",
            )
            ax.scatter(
                coords[y_test == 1, 0],
                coords[y_test == 1, 1],
                s=32,
                marker="x",
                label="Anomaly",
            )
            ax.set_title(title)
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.save, dpi=150)
        print(f"Saved figure to {args.save}")


if __name__ == "__main__":
    main()
