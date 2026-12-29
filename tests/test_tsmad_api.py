"""API and contract tests for tsmad.TSMAD."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tsmad import TSMAD, BaseDetector


def _make_clean_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 8))
    X_test_norm = rng.normal(loc=0.0, scale=1.0, size=(60, 8))
    X_test_anom = rng.normal(loc=5.0, scale=1.0, size=(20, 8))
    X_test = np.vstack([X_test_norm, X_test_anom])
    y_test = np.concatenate([np.zeros(60, dtype=int), np.ones(20, dtype=int)])
    return X_train, X_test, y_test


def test_inherits_base_detector_and_default_hyperparams() -> None:
    model = TSMAD()
    assert isinstance(model, BaseDetector)
    assert model.k_neighbors == 10
    assert model.contamination == 0.01
    assert model.min_eigenvalue == 1e-6
    assert model.gamma == 1e-3
    assert model.variance_ratio == 0.90
    assert model.metric == "binary"
    assert model.n_jobs == -1


def test_unfitted_methods_raise_runtime_error() -> None:
    model = TSMAD(n_jobs=1)
    X = np.zeros((10, 4), dtype=np.float32)

    with pytest.raises(RuntimeError, match="not fitted"):
        model.transform(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.training_scores(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.decision_function(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(X)


def test_fit_transform_decision_function_and_predict_contract() -> None:
    X_train, X_test, y_test = _make_clean_data()
    model = TSMAD(n_jobs=1)

    returned = model.fit(X_train)
    assert returned is model
    assert model.theta is not None
    assert model.theta.shape[0] == X_train.shape[1]
    assert model.threshold is not None and model.threshold >= 0.0
    assert model.projected_train_ is not None
    assert model.projected_train_.shape == (X_train.shape[0], model.theta.shape[1])

    Z = model.transform(X_test)
    assert Z.shape == (X_test.shape[0], model.theta.shape[1])
    assert Z.dtype == np.float32

    train_scores = model.training_scores(X_train)
    assert train_scores.shape == (X_train.shape[0],)
    assert np.all(np.isfinite(train_scores))
    assert np.all(train_scores >= 0.0)

    scores = model.decision_function(X_test)
    assert scores.shape == (X_test.shape[0],)
    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))
    assert roc_auc_score(y_test, scores) > 0.99

    y_pred, y_proba = model.predict(X_test)
    assert y_pred.shape == (X_test.shape[0],)
    assert set(np.unique(y_pred)).issubset({0, 1})
    assert y_proba.shape == (X_test.shape[0], 2)
    assert np.all((y_proba >= 0.0) & (y_proba <= 1.0))
    np.testing.assert_allclose(y_proba.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(y_pred, (scores > model.threshold).astype(int))


@pytest.mark.parametrize("metric", ["binary", "heat", "cosine", "identity"])
def test_all_affinity_metrics_fit_and_score(metric: str) -> None:
    X_train, X_test, y_test = _make_clean_data(seed=7)
    model = TSMAD(metric=metric, n_jobs=1).fit(X_train)
    scores = model.decision_function(X_test)
    assert np.all(np.isfinite(scores))
    assert roc_auc_score(y_test, scores) > 0.95
