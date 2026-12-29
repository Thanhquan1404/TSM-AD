"""Unit tests for tsmad.w_matrix.construct_W."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from tsmad.w_matrix import construct_W


@pytest.mark.parametrize("metric", ["identity", "binary", "heat", "cosine"])
def test_construct_w_returns_symmetric_csr(metric: str) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))

    W = construct_W(X, k_neighbors=5, metric=metric, n_jobs=1)

    assert sparse.isspmatrix_csr(W)
    assert W.shape == (40, 40)
    diff = (W - W.T).toarray()
    np.testing.assert_allclose(diff, 0.0, atol=1e-12)


def test_construct_w_binary_properties() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4))

    W = construct_W(X, k_neighbors=5, metric="binary", n_jobs=1)
    arr = W.toarray()

    # Zero self-loops and edge weights strictly in {0.0, 0.5, 1.0}
    np.testing.assert_allclose(np.diag(arr), 0.0)
    unique_vals = set(np.unique(arr))
    assert unique_vals.issubset({0.0, 0.5, 1.0})
    # Sum of weights = n * k_neighbors for symmetrized directed k-NN graph
    assert np.isclose(arr.sum(), 30 * 5)


def test_construct_w_heat_weights_bounded() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(25, 5))

    W = construct_W(X, k_neighbors=4, metric="heat", t=2.0, n_jobs=1)
    assert np.all(W.data > 0.0)
    assert np.all(W.data <= 1.0 + 1e-12)


def test_construct_w_cosine_handles_zero_row() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 4))
    X[0] = 0.0

    W = construct_W(X, k_neighbors=4, metric="cosine", n_jobs=1)
    assert np.all(np.isfinite(W.data))


def test_construct_w_identity_equals_eye() -> None:
    X = np.ones((12, 3))
    W = construct_W(X, k_neighbors=5, metric="identity")
    np.testing.assert_allclose(W.toarray(), np.eye(12))


def test_construct_w_invalid_metric_raises() -> None:
    X = np.ones((10, 3))
    with pytest.raises(ValueError, match="Unsupported metric"):
        construct_W(X, k_neighbors=3, metric="manhattan")
