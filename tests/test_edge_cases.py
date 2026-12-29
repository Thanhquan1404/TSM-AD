"""Edge-case tests for TSM-AD."""

from __future__ import annotations

import numpy as np

from tsmad import TSMAD
from tsmad.model import _compute_tangent_score


def test_small_dataset_fewer_samples_than_k_neighbors() -> None:
    rng = np.random.default_rng(10)
    X_train = rng.normal(size=(5, 4)).astype(np.float32)
    X_test = rng.normal(size=(3, 4)).astype(np.float32)

    model = TSMAD(k_neighbors=10, n_jobs=1).fit(X_train)
    scores = model.decision_function(X_test)
    assert scores.shape == (3,)
    assert np.all(np.isfinite(scores))


def test_rank_deficient_and_constant_features() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(size=(60, 3))
    # Add collinear and zero columns
    X_train = np.column_stack([base, 2.0 * base[:, 0], np.zeros(60)]).astype(np.float32)
    X_test = np.column_stack(
        [rng.normal(size=(15, 3)), rng.normal(size=15), np.zeros(15)]
    ).astype(np.float32)

    model = TSMAD(k_neighbors=5, n_jobs=1).fit(X_train)
    assert model.theta is not None
    # Effective rank r <= 3
    assert model.theta.shape[1] <= 3
    scores = model.decision_function(X_test)
    assert np.all(np.isfinite(scores))


def test_all_zero_training_data_fallback() -> None:
    X_train = np.zeros((20, 4), dtype=np.float32)
    X_test = np.ones((5, 4), dtype=np.float32)

    model = TSMAD(k_neighbors=5, n_jobs=1).fit(X_train)
    assert model.theta is not None and model.theta.shape == (4, 1)
    scores = model.decision_function(X_test)
    assert scores.shape == (5,)
    assert np.all(np.isfinite(scores))


def test_empty_query_batch() -> None:
    rng = np.random.default_rng(12)
    X_train = rng.normal(size=(40, 5)).astype(np.float32)
    X_empty = np.empty((0, 5), dtype=np.float32)

    model = TSMAD(k_neighbors=5, n_jobs=1).fit(X_train)
    scores = model.decision_function(X_empty)
    assert scores.shape == (0,)


def test_collapsed_neighborhood_tangent_fallback() -> None:
    nbrs = np.ones((5, 3), dtype=np.float64)
    z = np.array([4.0, 1.0, 1.0], dtype=np.float64)
    score = _compute_tangent_score(z, nbrs)
    assert np.isclose(score, 3.0)
