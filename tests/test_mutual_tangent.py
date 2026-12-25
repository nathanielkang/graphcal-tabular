"""Checks for mutual-neighbor tangent sampling."""
from __future__ import annotations

import numpy as np

from src.graphcal.augmenter import GraphCalAugmenter, _neighbor_tables
from src.graphcal.mutual_tangent import (
    MutualTangentAugmenter,
    VARIANT_ID,
    _category_keys,
    _mutual_neighbors,
    _tangent_patch,
)


def _inherited_budget(density: np.ndarray, tau: float, kappa: float = 2.0) -> np.ndarray:
    gap = np.maximum(0.0, (tau - density) / max(tau, 1e-12))
    return np.ceil(kappa * gap).astype(int)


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


def test_finite_output_keeps_original_rows():
    X, y, cat_mask = _mixed_table(n=44, seed=3)
    result = MutualTangentAugmenter(random_state=11).fit_transform(X, y, cat_mask=cat_mask)
    assert result.diagnostics["variant"] == VARIANT_ID
    assert result.X_aug.shape[0] == result.y_aug.shape[0]
    assert result.X_aug.shape[0] >= X.shape[0]
    np.testing.assert_array_equal(result.X_aug[: X.shape[0]], X)
    np.testing.assert_array_equal(result.y_aug[: y.shape[0]], y)
    assert np.isfinite(result.X_aug).all()
    assert np.isfinite(result.y_aug).all()
    assert result.diagnostics["num_generated"] == result.diagnostics["num_accepted"]


def test_no_synth_when_anchor_has_no_mutual_neighbor():
    rng = np.random.default_rng(4)
    dense = rng.normal(0.0, 0.12, size=(36, 2))
    isolated = np.array([[8.5, -7.0]], dtype=np.float64)
    X = np.vstack((dense, isolated))
    y = 0.6 * X[:, 0] - 0.4 * X[:, 1]
    augmenter = MutualTangentAugmenter(random_state=2)
    result = augmenter.fit_transform(X, y)
    isolated_index = X.shape[0] - 1
    assert isolated_index in set(augmenter.sparse_indices_.tolist())
    generated_from = np.asarray(result.diagnostics["generated_from"], dtype=int)
    knn_k = int(result.diagnostics["k"])
    _, knn_idx = _neighbor_tables(augmenter.reference_z_, knn_k)
    mutual = [int(j) for j in knn_idx[isolated_index] if isolated_index in knn_idx[int(j)]]
    assert mutual == []
    assert isolated_index not in set(generated_from.tolist())
    assert result.diagnostics["num_no_tangent"] >= 1


def test_raw_category_keys_override_encoded_columns():
    X, y, cat_mask = _mixed_table(n=48, seed=1)
    encoded = X.copy()
    encoded[:, cat_mask] = encoded[:, cat_mask] + 0.01 * np.arange(X.shape[0])[:, None]
    raw = X[:, cat_mask]
    result = MutualTangentAugmenter(random_state=7).fit_transform(
        encoded, y, cat_mask=cat_mask, cat_raw=raw,
    )
    extra = result.X_aug.shape[0] - encoded.shape[0]
    generated_from = np.asarray(result.diagnostics["generated_from"], dtype=int)
    assert extra > 0
    generated = result.X_aug[encoded.shape[0] :]
    for row, anchor in zip(generated, generated_from):
        np.testing.assert_array_equal(row[cat_mask], encoded[anchor, cat_mask])
    augmenter = MutualTangentAugmenter(random_state=7)
    augmenter.fit_transform(encoded, y, cat_mask=cat_mask, cat_raw=raw)
    cat_idx = np.flatnonzero(cat_mask)
    keys_raw = _category_keys(encoded, cat_idx, cat_raw=raw)
    keys_encoded = _category_keys(encoded, cat_idx, cat_raw=None)
    _, knn_idx = _neighbor_tables(augmenter.reference_z_, augmenter.k_)
    patch_changed = False
    for anchor in augmenter.sparse_indices_:
        mutual = _mutual_neighbors(int(anchor), knn_idx)
        patch_raw = _tangent_patch(int(anchor), mutual, keys_raw, d_cat=int(cat_mask.sum()))
        patch_encoded = _tangent_patch(int(anchor), mutual, keys_encoded, d_cat=int(cat_mask.sum()))
        if not np.array_equal(np.sort(patch_raw), np.sort(patch_encoded)):
            patch_changed = True
            break
    assert patch_changed


def test_copied_categories_when_cat_mask_given():
    X, y, cat_mask = _mixed_table()
    result = MutualTangentAugmenter(random_state=7).fit_transform(X, y, cat_mask=cat_mask)
    extra = result.X_aug.shape[0] - X.shape[0]
    assert extra > 0
    generated = result.X_aug[X.shape[0] :]
    generated_from = np.asarray(result.diagnostics["generated_from"], dtype=int)
    assert generated_from.size == extra
    real_cats = {tuple(np.round(row[cat_mask], decimals=10)) for row in X}
    for row, anchor in zip(generated, generated_from):
        np.testing.assert_array_equal(row[cat_mask], X[anchor, cat_mask])
        key = tuple(np.round(row[cat_mask], decimals=10))
        assert key in real_cats


def test_noiseless_planar_relation_is_preserved():
    rng = np.random.default_rng(9)
    n_dense = 40
    dense_x = rng.normal(0.0, 0.20, size=(n_dense, 2))
    n_sparse = 8
    sparse_x = np.column_stack((
        np.linspace(4.0, 4.7, n_sparse),
        np.linspace(-3.4, -2.8, n_sparse),
    ))
    X = np.vstack((dense_x, sparse_x))
    y = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.25
    result = MutualTangentAugmenter(random_state=13).fit_transform(X, y)
    extra = result.X_aug.shape[0] - X.shape[0]
    assert extra > 0
    generated_X = result.X_aug[X.shape[0] :]
    generated_y = result.y_aug[y.shape[0] :]
    residual = generated_y - (1.5 * generated_X[:, 0] - 0.7 * generated_X[:, 1] + 0.25)
    np.testing.assert_allclose(residual, 0.0, atol=1e-8, rtol=0.0)
    assert np.isfinite(generated_X).all()
    assert np.isfinite(generated_y).all()


def test_emits_exactly_inherited_budget_per_generating_anchor():
    X, y, cat_mask = _mixed_table(n=52, seed=2)
    augmenter = MutualTangentAugmenter(random_state=19)
    result = augmenter.fit_transform(X, y, cat_mask=cat_mask, cat_raw=X[:, cat_mask])
    extra = result.X_aug.shape[0] - X.shape[0]
    generated_from = np.asarray(result.diagnostics.get("generated_from", []), dtype=int)
    assert extra == result.diagnostics["num_generated"]
    assert generated_from.size == extra
    budgets = _inherited_budget(augmenter.density_, float(result.diagnostics["tau"]))
    if extra == 0:
        return
    for anchor in np.unique(generated_from):
        count = int(np.sum(generated_from == anchor))
        assert count == int(budgets[int(anchor)])
        assert count != 2 * int(budgets[int(anchor)])


def test_same_category_partners_define_the_tangent_when_enough_remain():
    X, y, cat_mask = _mixed_table(n=56, seed=8)
    raw = X[:, cat_mask]
    augmenter = MutualTangentAugmenter(random_state=4)
    result = augmenter.fit_transform(X, y, cat_mask=cat_mask, cat_raw=raw)
    keys = _category_keys(X, np.flatnonzero(cat_mask), cat_raw=raw)
    _, knn_idx = _neighbor_tables(augmenter.reference_z_, int(result.diagnostics["k"]))
    generated_from = np.asarray(result.diagnostics.get("generated_from", []), dtype=int)
    assert generated_from.size > 0
    locked = 0
    for anchor in np.unique(generated_from):
        mutual = _mutual_neighbors(int(anchor), knn_idx)
        patch = _tangent_patch(int(anchor), mutual, keys, d_cat=int(cat_mask.sum()))
        same = [j for j in mutual if np.array_equal(keys[int(anchor)], keys[int(j)])]
        if len(same) >= 2:
            np.testing.assert_array_equal(np.sort(patch), np.sort(np.asarray(same, dtype=int)))
            locked += 1
    assert locked >= 1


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
