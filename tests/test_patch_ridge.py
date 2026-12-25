"""Checks for distance-capped patch ridge augmentation."""
from __future__ import annotations

import numpy as np

from src.graphcal.augmenter import GraphCalAugmenter
from src.graphcal.patch_ridge import PatchRidgeAugmenter


def _mixed_table(n: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_dense = n - 10
    dense = rng.normal(0.0, 0.35, size=(n_dense, 3))
    sparse = rng.normal(3.2, 0.25, size=(10, 3))
    num = np.vstack((dense, sparse))
    cat_a = rng.integers(0, 3, size=n).astype(np.float64)
    cat_b = rng.integers(0, 4, size=n).astype(np.float64)
    X = np.column_stack((num, cat_a, cat_b))
    y = 1.4 * num[:, 0] - 0.8 * num[:, 1] + 0.3 * num[:, 2] + rng.normal(0.0, 0.05, size=n)
    cat_mask = np.array([False, False, False, True, True])
    return X.astype(np.float64), y.astype(np.float64), cat_mask


def test_copied_categoricals_match_a_real_row():
    X, y, cat_mask = _mixed_table()
    result = PatchRidgeAugmenter(random_state=7).fit_transform(X, y, cat_mask=cat_mask)
    extra = result.X_aug.shape[0] - X.shape[0]
    assert extra > 0
    generated = result.X_aug[X.shape[0] :]
    real_cats = {tuple(np.round(row[cat_mask], decimals=10)) for row in X}
    for row in generated:
        key = tuple(np.round(row[cat_mask], decimals=10))
        assert key in real_cats
        matched = np.any(np.all(np.isclose(X[:, cat_mask], row[cat_mask], atol=1e-8), axis=1))
        assert matched


def test_simplex_and_outward_paths_are_finite_and_keep_original_rows():
    X, y, cat_mask = _mixed_table(n=44, seed=3)
    result = PatchRidgeAugmenter(random_state=11).fit_transform(X, y, cat_mask=cat_mask)
    assert result.X_aug.shape[0] == result.y_aug.shape[0]
    assert result.X_aug.shape[0] >= X.shape[0]
    np.testing.assert_array_equal(result.X_aug[: X.shape[0]], X)
    np.testing.assert_array_equal(result.y_aug[: y.shape[0]], y)
    assert np.isfinite(result.X_aug).all()
    assert np.isfinite(result.y_aug).all()
    assert result.diagnostics["num_generated"] >= result.diagnostics["num_accepted"]


def test_current_graphcal_augmenter_smoke_unchanged():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 4))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.2, size=40)
    result = GraphCalAugmenter(random_state=5).fit_transform(X, y)
    assert result.X_aug.shape[0] == result.y_aug.shape[0]
    assert result.X_aug.shape[0] >= X.shape[0]
    np.testing.assert_array_equal(result.X_aug[: X.shape[0]], X)
    np.testing.assert_array_equal(result.y_aug[: y.shape[0]], y)
    assert np.isfinite(result.X_aug).all()
    assert np.isfinite(result.y_aug).all()
