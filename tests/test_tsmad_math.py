"""Mathematical property and invariant tests for TSM-AD."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from tsmad import TSMAD
from tsmad.model import _compute_tangent_score


def test_whitened_intrinsic_spectrum_bounded_in_zero_two() -> None:
    """Paper Theorem: eigenvalues of S_proj lie strictly within [0, 2]."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 12)).astype(np.float32)

    model = TSMAD(k_neighbors=10, metric="binary", n_jobs=1)
    S_int, S_glob = model._compute_manifold_matrices(X)

    eigvals_g, Q = eigh(S_glob.astype(np.float64))
    mask = eigvals_g > model.min_eigenvalue
    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigvals_g[mask]))
    Q_r = Q[:, mask]

    S_proj = D_inv_sqrt @ (Q_r.T @ S_int @ Q_r) @ D_inv_sqrt
    S_proj = 0.5 * (S_proj + S_proj.T)
    eigvals_proj = eigh(S_proj, eigvals_only=True)

    assert np.min(eigvals_proj) >= -1e-9
    assert np.max(eigvals_proj) <= 2.0 + 1e-9


def test_positive_uniform_scaling_invariance() -> None:
    """Affine/scale invariance: scaling X by alpha > 0 preserves anomaly scores."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(120, 6)).astype(np.float32)
    X_test = rng.normal(size=(40, 6)).astype(np.float32)

    alpha = 7.5
    m1 = TSMAD(k_neighbors=10, gamma=1e-3, variance_ratio=0.90, n_jobs=1).fit(X_train)
    m2 = TSMAD(k_neighbors=10, gamma=1e-3, variance_ratio=0.90, n_jobs=1).fit(alpha * X_train)

    s1 = m1.decision_function(X_test)
    s2 = m2.decision_function(alpha * X_test)
    np.testing.assert_allclose(s1, s2, rtol=1e-4, atol=1e-4)


def test_deterministic_outputs() -> None:
    """TSM-AD is closed-form and deterministic across repeated fits."""
    rng = np.random.default_rng(99)
    X_train = rng.normal(size=(100, 10)).astype(np.float32)
    X_test = rng.normal(size=(30, 10)).astype(np.float32)

    m1 = TSMAD(n_jobs=1).fit(X_train)
    m2 = TSMAD(n_jobs=1).fit(X_train)

    np.testing.assert_array_equal(m1.theta, m2.theta)
    np.testing.assert_array_equal(m1.decision_function(X_test), m2.decision_function(X_test))


def test_tangent_score_geometry_exact_values() -> None:
    """Verify Eq. (tangent score): zero inside tangent envelope, exact orthogonal & excess error."""
    # Neighbors lie purely in the x-y plane inside a circle of radius 1.0 around origin
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    nbrs = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])

    # Query inside tangent disk (z=0, r=0.5 <= 1.0) -> score == 0
    s_inside = _compute_tangent_score(np.array([0.5, 0.0, 0.0]), nbrs, variance_ratio=0.90)
    assert np.isclose(s_inside, 0.0, atol=1e-7)

    # Purely orthogonal perturbation (z=2.0) -> score == 2.0
    s_perp = _compute_tangent_score(np.array([0.0, 0.0, 2.0]), nbrs, variance_ratio=0.90)
    assert np.isclose(s_perp, 2.0, atol=1e-6)

    # Combined orthogonal (3.0) + tangential excess (5.0 - 1.0 = 4.0) -> hypot(3, 4) == 5.0
    s_both = _compute_tangent_score(np.array([5.0, 0.0, 3.0]), nbrs, variance_ratio=0.90)
    assert np.isclose(s_both, 5.0, atol=1e-6)
