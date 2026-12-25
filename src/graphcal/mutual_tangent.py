"""Mutual-neighbor tangent sampling with preserved categories.

Revision 1 keeps GraphCal joint encoding, neighbor count, Euclidean
k-nearest-neighbor graph, 30th-percentile sparsity, inherited kappa, and
integer budgets. Synthetic pairs are unshrunk Gaussian draws in the local
continuous tangent of the mutual-neighbor patch, with raw categorical
values copied from the anchor.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from .augmenter import GraphCalResult, _neighbor_tables


VARIANT_ID = "graphcal_tangent"

_EPS = 1e-12
_EPS_S = 1e-8
_Q_PERCENTILE = 30.0
_KAPPA = 2.0
_ALPHA_Y = 1.0


def _as_cat_mask(cat_mask: np.ndarray | None, d: int) -> np.ndarray:
    if cat_mask is None:
        return np.zeros(d, dtype=bool)
    mask = np.asarray(cat_mask, dtype=bool).reshape(-1)
    if mask.size != d:
        raise ValueError("cat_mask must mark every predictor column")
    return mask


def _normalize_key_value(value: Any) -> Any:
    if value is None:
        return "<missing>"
    if isinstance(value, float) and not np.isfinite(value):
        return "<missing>"
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    text = str(value)
    if text in {"", "nan", "None", "<NA>"}:
        return "<missing>"
    return value


def _category_keys(
    X: np.ndarray,
    cat_idx: np.ndarray,
    cat_raw: np.ndarray | None = None,
) -> np.ndarray:
    """Raw categorical tuples used only for same-category membership."""
    n = X.shape[0]
    if cat_idx.size == 0:
        return np.empty((n, 0), dtype=object)
    if cat_raw is None:
        block = np.asarray(X)[:, cat_idx]
    else:
        block = np.asarray(cat_raw)
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        if block.shape[0] != n or block.shape[1] != cat_idx.size:
            raise ValueError("cat_raw must align with rows and categorical columns")
    keys = np.empty((n, cat_idx.size), dtype=object)
    for i in range(n):
        for t, value in enumerate(block[i]):
            keys[i, t] = _normalize_key_value(value)
    return keys


def _same_category(keys: np.ndarray, i: int, j: int) -> bool:
    if keys.shape[1] == 0:
        return True
    return bool(np.array_equal(keys[i], keys[j]))


def _mutual_neighbors(anchor: int, knn_idx: np.ndarray) -> np.ndarray:
    directed = knn_idx[anchor]
    mutual = [anchor]
    for j in directed:
        j_int = int(j)
        if anchor in knn_idx[j_int]:
            mutual.append(j_int)
    return np.asarray(sorted(set(mutual)), dtype=int)


def _tangent_patch(
    anchor: int,
    mutual: np.ndarray,
    keys: np.ndarray,
    d_cat: int,
) -> np.ndarray:
    if d_cat > 0:
        same = np.asarray(
            [j for j in mutual if _same_category(keys, anchor, int(j))],
            dtype=int,
        )
        if same.size >= 2:
            return same
    return mutual


def _kernel_weights(z_patch: np.ndarray, z_anchor: np.ndarray, bandwidth: float) -> np.ndarray:
    delta = z_patch - np.asarray(z_anchor, dtype=np.float64).reshape(1, -1)
    sq = np.einsum("ij,ij->i", delta, delta)
    phi = np.exp(-sq / (2.0 * bandwidth * bandwidth))
    total = float(phi.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(z_patch.shape[0], 1.0 / max(z_patch.shape[0], 1), dtype=np.float64)
    return phi / total


class MutualTangentAugmenter:
    """Unshrunk mutual-neighbor tangent generator for GraphCal anchors."""

    def __init__(
        self,
        k: int | None = None,
        q_percentile: float = _Q_PERCENTILE,
        kappa: float = _KAPPA,
        alpha_y: float = _ALPHA_Y,
        random_state: int = 42,
    ) -> None:
        self.k = k
        self.q_percentile = q_percentile
        self.kappa = kappa
        self.alpha_y = alpha_y
        self.seed = random_state

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cat_mask: np.ndarray | None = None,
        cat_raw: np.ndarray | None = None,
    ) -> GraphCalResult:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 3:
            raise ValueError("Mutual tangent sampling requires at least three paired rows")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Mutual tangent inputs must be finite")
        if not 0 < self.alpha_y <= 1 or not 0 < self.q_percentile < 100:
            raise ValueError("Invalid target weight or sparsity percentile")
        if self.kappa <= 0:
            raise ValueError("Invalid budget multiplier")

        n, d = X.shape
        cat_mask_arr = _as_cat_mask(cat_mask, d)
        num_mask = ~cat_mask_arr
        d_num = int(num_mask.sum())
        d_cat = int(cat_mask_arr.sum())
        cat_idx = np.flatnonzero(cat_mask_arr)
        keys = _category_keys(X, cat_idx, cat_raw=cat_raw)

        self.random_state = np.random.default_rng(self.seed)
        k = self.k or min(int(math.ceil(2.0 * math.sqrt(n))), 50, n - 1)
        k = min(int(k), n - 1)
        if k < 1:
            raise ValueError("Neighborhood size must exclude self and stay inside the sample")

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        Xn = x_scaler.fit_transform(X)
        yn = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)
        z = np.concatenate([Xn, (self.alpha_y * yn).reshape(-1, 1)], axis=1)
        knn_dists, knn_idxs = _neighbor_tables(z, k)
        density = 1.0 / (np.mean(knn_dists, axis=1) + _EPS)
        tau = float(np.percentile(density, self.q_percentile, method="linear"))
        sparse_indices = np.flatnonzero(density < tau)

        if d_num == 0:
            w_all = (self.alpha_y * yn).reshape(-1, 1)
        else:
            w_all = np.column_stack((Xn[:, num_mask], self.alpha_y * yn))

        diagnostics: dict[str, Any] = {
            "variant": VARIANT_ID,
            "k": int(k),
            "tau": tau,
            "joint_dimension": int(z.shape[1]),
            "d_num": d_num,
            "d_cat": d_cat,
            "num_sparse_nodes": int(sparse_indices.size),
            "num_generated": 0,
            "num_accepted": 0,
            "num_no_tangent": 0,
            "augmentation_ratio": 0.0,
        }
        self.x_scaler_ = x_scaler
        self.y_scaler_ = y_scaler
        self.reference_z_ = np.array(z, dtype=np.float64, copy=True)
        self.density_ = np.array(density, dtype=np.float64, copy=True)
        self.sparse_indices_ = np.array(sparse_indices, dtype=int, copy=True)
        self.k_ = int(k)
        self.cat_mask_ = cat_mask_arr.copy()

        if sparse_indices.size == 0:
            return GraphCalResult(X.copy(), y.copy(), diagnostics)

        generated_X: list[np.ndarray] = []
        generated_y: list[float] = []
        num_generated = 0
        num_no_tangent = 0
        generated_from: list[int] = []

        for i in sparse_indices[np.argsort(density[sparse_indices], kind="stable")]:
            rho_i = float(density[i])
            budget = int(math.ceil(self.kappa * max(0.0, (tau - rho_i) / max(tau, _EPS))))
            if budget <= 0:
                continue

            mutual = _mutual_neighbors(int(i), knn_idxs)
            patch = _tangent_patch(int(i), mutual, keys, d_cat)
            m_i = int(patch.size)
            if m_i < 2:
                num_no_tangent += 1
                continue

            others = patch[patch != i]
            spacing = np.linalg.norm(z[others] - z[i], axis=1)
            h_i = max(float(np.median(spacing)), _EPS_S)
            phi_bar = _kernel_weights(z[patch], z[i], h_i)
            w_patch = w_all[patch]
            w_bar = phi_bar @ w_patch
            centered = w_patch - w_bar.reshape(1, -1)
            W_i = np.sqrt(np.maximum(phi_bar, 0.0))[:, None] * centered

            for _ in range(budget):
                xi = self.random_state.standard_normal(m_i)
                w_star = w_bar + W_i.T @ xi
                x_star_std = Xn[i].copy()
                if d_num == 0:
                    y_star_std = float(w_star[0] / self.alpha_y)
                else:
                    x_star_std[num_mask] = w_star[:-1]
                    y_star_std = float(w_star[-1] / self.alpha_y)
                if d_cat > 0:
                    x_star_std[cat_mask_arr] = Xn[i, cat_mask_arr]
                x_back = x_scaler.inverse_transform(x_star_std.reshape(1, -1)).reshape(-1)
                y_back = float(y_scaler.inverse_transform(np.array([[y_star_std]]))[0, 0])
                if d_cat > 0:
                    x_back[cat_mask_arr] = X[i, cat_mask_arr]
                generated_X.append(x_back)
                generated_y.append(y_back)
                generated_from.append(int(i))
                num_generated += 1

        if generated_X:
            X_aug = np.vstack([X, np.asarray(generated_X, dtype=np.float64)])
            y_aug = np.concatenate([y, np.asarray(generated_y, dtype=np.float64)])
        else:
            X_aug = X.copy()
            y_aug = y.copy()
        diagnostics.update({
            "num_generated": int(num_generated),
            "num_accepted": int(num_generated),
            "num_no_tangent": int(num_no_tangent),
            "augmentation_ratio": float((len(y_aug) - len(y)) / max(len(y), 1)),
            "generated_from": np.asarray(generated_from, dtype=int),
        })
        return GraphCalResult(X_aug, y_aug, diagnostics)
