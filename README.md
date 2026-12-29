# TSM-AD: A Tuning-Free Spectral Manifold Metric for Tabular Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Under Review](https://img.shields.io/badge/Paper-Under%20Review-orange.svg)](#citation)

Official standalone Python implementation of **TSM-AD** (*Tangent-Space Spectral Manifold Anomaly Detector*) from:

> **TSM-AD: A Tuning-Free Spectral Manifold Metric for Tabular Anomaly Detection**  
> Thanh-Quan Nguyen, Van-Hoi Nguyen  
> *University of Information Technology, Vietnam National University, Ho Chi Minh City, Vietnam*  
> *(Manuscript currently under review)*

---

## Overview

**TSM-AD** is a closed-form, deterministic, tuning-free one-class anomaly detector for tabular data that runs entirely on CPU with zero neural network training or synthetic anomaly injection. It combines two geometric components:

1. **Affine-Invariant Full-Spectrum Spectral Manifold Projection**: Constructs a symmetric $k$-nearest-neighbor affinity graph $W = \frac{1}{2}(A + A^\top)$, its graph Laplacian intrinsic scatter $S_{\mathrm{int}} = X^\top L X$, and degree-weighted global scatter $S_{\mathrm{glob}} = X^\top D X$. Retaining all supported eigen-directions yields a whitened intrinsic spectrum strictly bounded in $[0, 2]$ and a trace-scaled regularized metric $\Omega = Q_r (Q_r^\top S_{\mathrm{int}} Q_r + \tilde{\gamma} Q_r^\top S_{\mathrm{glob}} Q_r)^{-1} Q_r^\top$.
2. **Local Tangent-Plane PCA Scoring**: Rather than relying on isotropic Euclidean distance in the projected subspace, each query $z = \Theta^\top x$ fits an orthonormal local $q$-dimensional tangent plane via economy SVD over its $k$ nearest projected nominal neighbors (retaining cumulative variance $\eta_{\mathrm{var}} = 0.90$) and scores the combined off-manifold orthogonal error and out-of-envelope tangential excess:
   $$s(x) = \sqrt{\|\Delta_\perp\|_2^2 + \max\!\big(0,\; \|\Delta_\parallel\|_2 - r_k\big)^2}$$

---

## Headline Benchmark Highlights (47 ADBench Datasets)

Evaluated with fixed tuning-free defaults ($k_{\mathrm{nbr}} = 10$, $\epsilon = 10^{-3}$, $\eta_{\mathrm{var}} = 0.90$, binary $W$) against 15 leading classical, spectral, proximity, tree, statistical, and deep baselines:

| Benchmark Protocol | Metric | TSM-AD | Highlights |
| --- | --- | --- | --- |
| **RQ1: 47 Classical ADBench Datasets** | Mean AUCROC / AUCPR | **0.876** / **0.626** | #1 mean & #1 average rank (4.74 / 4.33) |
| **RQ2: Stress Robustness** | Irrelevant Features (up to 50%) & Duplicated Anomalies (up to 6x) | **#1** | Resilient to noise & duplication without re-tuning |
| **RQ3: 4 Synthetic Archetypes** | Mean AUCROC / AUCPR | **0.951** / **0.832** | #1 cross-archetype; strong on *Local* & *Dependency* |
| **RQ4b: Large-Scale CPU Scaling** | 500,000 *Donors* samples | **266.07 s** / **537 MB RAM** | Zero GPU VRAM required |

---

## Installation

### From Source (Editable Install)

```bash
git clone -b develop https://github.com/Thanhquan1404/TSM-AD.git
cd TSM-AD
pip install -e .
```

### Dependencies Only

```bash
pip install -r requirements.txt
```

Optional extras:

```bash
pip install -e ".[viz]"   # matplotlib for latent-space visualization examples
pip install -e ".[dev]"   # pytest and ruff for development & testing
```

---

## Quickstart

`TSM-AD` expects externally standardized features (fit strictly on nominal training data to avoid leakage):

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from tsmad import TSMAD

# 1. Prepare nominal training data and mixed test data
rng = np.random.default_rng(42)
X_train = rng.normal(loc=0.0, scale=1.0, size=(500, 16))
X_test_normal = rng.normal(loc=0.0, scale=1.0, size=(100, 16))
X_test_anomaly = rng.normal(loc=4.0, scale=1.5, size=(20, 16))
X_test = np.vstack([X_test_normal, X_test_anomaly])

# 2. Fit StandardScaler strictly on nominal training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Fit TSM-AD with tuning-free defaults
detector = TSMAD(
    k_neighbors=10,
    gamma=1e-3,
    variance_ratio=0.90,
    metric="binary",
    contamination=0.01,
)
detector.fit(X_train_scaled)

# 4. Score and predict
scores = detector.decision_function(X_test_scaled)   # continuous anomaly deviance
y_pred, y_proba = detector.predict(X_test_scaled)    # binary labels (0/1) and [p_norm, p_anom]
Z_test = detector.transform(X_test_scaled)           # projected spectral coordinates
```

---

## API Summary

### `TSMAD(...)`

| Parameter | Default | Description |
| --- | --- | --- |
| `k_neighbors` | `10` | Number of neighbors ($k_{\mathrm{nbr}}$) for the $k$-NN graph and local tangent-plane SVD. |
| `contamination` | `0.01` | Nominal quantile calibration level $\nu$ for `predict()` binary thresholding. |
| `min_eigenvalue` | `1e-6` | Eigenvalue floor ($\epsilon_{\min}$) filtering degenerate global scatter directions. |
| `gamma` | `1e-3` | Trace-scaled regularization constant ($\epsilon$) applied to whitened intrinsic scatter. |
| `variance_ratio` | `0.90` | Cumulative variance ratio ($\eta_{\mathrm{var}}$) determining local tangent dimension $q$. |
| `metric` | `"binary"` | Affinity weight scheme for $W$: `"binary"`, `"heat"`, `"cosine"`, or `"identity"`. |
| `n_jobs` | `-1` | Number of CPU threads for nearest-neighbor graph and query operations. |

### Methods

- `fit(X_train) -> self`: Learns the projection matrix $\Theta$, builds the projected neighbor index, and calibrates `self.threshold` via leave-one-out nominal scores.
- `transform(X) -> ndarray`: Projects standardized samples into the spectral manifold subspace (`X @ theta`).
- `decision_function(X) -> ndarray`: Computes continuous Local Tangent-Plane PCA deviance scores (higher = more anomalous).
- `training_scores(X_train) -> ndarray`: Computes leave-one-out nominal scores (excluding self) for threshold calibration.
- `predict(X) -> tuple[ndarray, ndarray]`: Returns `(y_predict, y_scores)` where `y_predict` has binary labels (`0` = normal, `1` = anomaly) and `y_scores` has shape `(n_samples, 2)`.

---

## Repository Structure

```text
TSM-AD/
├── tsmad/                     # Core TSM-AD Python package
│   ├── __init__.py
│   ├── _base.py               # Minimal BaseDetector contract
│   ├── w_matrix.py            # Sparse symmetric k-NN affinity matrix construction
│   └── model.py               # TSMAD model & Local Tangent-Plane PCA scorer
├── examples/                  # Usage and evaluation scripts
│   ├── 01_quickstart.py       # Basic synthetic detection workflow
│   ├── 02_adbench_5fold_cv.py # Paper-style leakage-free 5-fold stratified one-class CV
│   └── 03_latent_space_viz.py # Subspace projection and score separation demo
├── tests/                     # Pytest verification suite
│   ├── test_w_matrix.py
│   ├── test_tsmad_api.py
│   ├── test_tsmad_math.py
│   └── test_edge_cases.py
├── pyproject.toml
├── setup.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Experiment Results (RQ1–RQ6)

Full per-fold CSV logs, aggregated statistical tables, and publication figures for all six research questions (RQ1–RQ6 across all 47 ADBench datasets) are archived externally on Google Drive to keep this repository lightweight:

- **Google Drive Archive**: *[Link will be added upon manuscript publication]*

---

## Running Tests

```bash
pytest
```

---

## Citation

This manuscript is currently **under review**. Citation details will be updated upon acceptance:

```bibtex
@article{nguyen2026tsmad,
  title   = {TSM-AD: A Tuning-Free Spectral Manifold Metric for Tabular Anomaly Detection},
  author  = {Nguyen, Thanh-Quan and Nguyen, Van-Hoi},
  journal = {Manuscript under review},
  year    = {2026}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
