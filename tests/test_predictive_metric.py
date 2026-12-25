"""Checks for Revision 3 predictive-metric augmentation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graphcal.augmenter import GraphCalResult
from src.graphcal.predictive_metric import PredictiveMetricAugmenter


def _tiny_xy(n: int = 40, d: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = 1.4 * x[:, 0] - 0.3 * x[:, 1] + 0.05 * rng.normal(size=n)
    return x, y


def test_metric_spd_trace_and_eigenvalue_floor():
    x, y = _tiny_xy()
    aug = PredictiveMetricAugmenter(random_state=0)
    aug.fit_transform(x, y)
    metric = np.asarray(aug.M_, dtype=np.float64)
    d = x.shape[1]
    assert metric.shape == (d, d)
    np.testing.assert_allclose(metric, metric.T, atol=1e-10)
    evals = np.linalg.eigvalsh(metric)
    assert np.all(evals > 0.0)
    np.testing.assert_allclose(float(np.trace(metric)), float(d), atol=1e-8)
    assert float(np.min(evals)) >= 0.35 - 1e-6


def test_budget_never_exceeds_three():
    x, y = _tiny_xy(n=50, d=4, seed=1)
    aug = PredictiveMetricAugmenter(random_state=1)
    result = aug.fit_transform(x, y)
    assert hasattr(aug, "budgets_")
    assert int(np.max(aug.budgets_)) <= 3
    extra = int(result.y_aug.size - y.size)
    assert extra <= 3 * int(np.sum(aug.budgets_ > 0))


def test_output_finite_and_original_rows_preserved():
    x, y = _tiny_xy(n=36, d=3, seed=2)
    aug = PredictiveMetricAugmenter(random_state=2)
    result = aug.fit_transform(x, y)
    assert isinstance(result, GraphCalResult)
    assert np.isfinite(result.X_aug).all()
    assert np.isfinite(result.y_aug).all()
    np.testing.assert_array_equal(result.X_aug[: x.shape[0]], x)
    np.testing.assert_array_equal(result.y_aug[: y.size], y)
    assert result.X_aug.shape[1] == x.shape[1]
    assert result.X_aug.shape[0] == result.y_aug.size


def test_euclidean_freeze_attributes_exist_after_fit():
    x, y = _tiny_xy(n=32, d=3, seed=3)
    aug = PredictiveMetricAugmenter(random_state=3)
    aug.fit_transform(x, y)
    assert hasattr(aug, "sparse_indices_euclidean_")
    assert hasattr(aug, "reference_z_euclidean_")
    sparse = np.asarray(aug.sparse_indices_euclidean_)
    reference = np.asarray(aug.reference_z_euclidean_)
    assert sparse.ndim == 1
    assert reference.shape == (x.shape[0], x.shape[1] + 1)
    assert np.isfinite(reference).all()
    if sparse.size:
        assert int(sparse.min()) >= 0
        assert int(sparse.max()) < x.shape[0]
