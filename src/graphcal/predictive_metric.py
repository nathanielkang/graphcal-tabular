"""Revision 3: predictive-subspace graph with capped error-coupled budgets.

Fold-local Gaussian kernel ridge cross-fitting builds a trace-normalized
metric with an isotropic floor. Synthetic pairs are drawn in predictive
coordinates, screened locally, and mapped back to original units. The
Euclidean joint-sparse evaluation set stays frozen on a side GraphCal fit.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .augmenter import (
    GraphCalAugmenter,
    GraphCalResult,
    _neighbor_tables,
    k_nearest_indices,
    scaled_identity_ledoit_wolf,
)


_EPS = 1e-12
_EPS_DIST = 1e-8
_EPS_BW = 1e-6
_ETA0 = 0.35
_LAMBDA_SUR = 0.1
_LAMBDA_SCR = 0.1
_NYSTROM_TRIGGER = 2000
_NYSTROM_CENTERS = 1000
_N_FOLDS = 5
_CLIP_PERCENTILE = 95.0
_W_SP = 0.50
_W_ERR = 0.35
_W_TAIL = 0.15
_PRIORITY_PERCENTILE = 70.0
_KAPPA = 2.0
_B_MAX = 3
_GAMMA = 1.5
_DELTA_U = 2.5
_SIGMA_MULT = 3.0
_SIGMA_FLOOR = 0.10
_HOP_COUNT = 2
_MAX_HOPS = 4
_ALPHA_Y = 1.0
_SMOOTHING = 10.0


def _positive_scale(values: np.ndarray) -> np.ndarray:
    scale = np.std(values, axis=0, ddof=0)
    scale = np.asarray(scale, dtype=np.float64)
    scale[~np.isfinite(scale) | (scale <= 0.0)] = 1.0
    return scale


def _positive_scalar_scale(values: np.ndarray) -> float:
    scale = float(np.std(np.asarray(values, dtype=np.float64), ddof=0))
    if not np.isfinite(scale) or scale <= 0.0:
        return 1.0
    return scale


def _median_impute(column: np.ndarray, median: float) -> np.ndarray:
    values = np.asarray(column, dtype=np.float64)
    return np.where(np.isfinite(values), values, median)


def _column_median(column: np.ndarray) -> float:
    values = np.asarray(column, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        return 0.0
    return float(np.median(values[valid]))


def _looks_raw_categorical(column: np.ndarray) -> bool:
    array = np.asarray(column)
    return array.dtype == object or array.dtype.kind in {"U", "S", "O"}


def _category_keys(column: np.ndarray) -> np.ndarray:
    keys = []
    for value in np.asarray(column).reshape(-1):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            keys.append("<missing>")
        else:
            text = str(value)
            keys.append("<missing>" if text in {"", "nan", "None", "<NA>"} else text)
    return np.asarray(keys, dtype=object)


def _loo_smoothed_encoding(
    keys: np.ndarray,
    y: np.ndarray,
    smoothing: float = _SMOOTHING,
) -> tuple[np.ndarray, dict[str, float], float]:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = y.size
    if n < 2:
        raise ValueError("Leave-one-out encoding needs at least two labels")
    global_mean = float(y.mean())
    stats: dict[str, list[float]] = {}
    for key, target in zip(keys, y):
        bucket = stats.setdefault(str(key), [0.0, 0.0])
        bucket[0] += float(target)
        bucket[1] += 1.0
    mapping = {
        key: (total + smoothing * global_mean) / (count + smoothing)
        for key, (total, count) in stats.items()
    }
    encoded = np.empty(n, dtype=np.float64)
    y_sum = float(y.sum())
    prior = (y_sum - y) / (n - 1)
    for i, key in enumerate(keys):
        total, count = stats[str(key)]
        encoded[i] = (total - y[i] + smoothing * prior[i]) / (count - 1.0 + smoothing)
    return encoded, mapping, global_mean


def _apply_category_mapping(
    keys: np.ndarray,
    mapping: dict[str, float],
    default: float,
) -> np.ndarray:
    return np.asarray([mapping.get(str(key), default) for key in keys], dtype=np.float64)


def _standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - mean) / scale


def _pairwise_median_distance(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n < 2:
        return _EPS_BW
    sq = np.einsum("ij,ij->i", points, points)
    chunks: list[np.ndarray] = []
    block = 512
    for start in range(0, n, block):
        stop = min(start + block, n)
        dist_sq = sq[start:stop, None] + sq[None, :] - 2.0 * points[start:stop] @ points.T
        dist_sq = np.maximum(dist_sq, 0.0)
        for local, row in enumerate(range(start, stop)):
            if row + 1 < n:
                chunks.append(np.sqrt(dist_sq[local, row + 1 :]))
    if not chunks:
        return _EPS_BW
    median = float(np.median(np.concatenate(chunks)))
    if not np.isfinite(median):
        return _EPS_BW
    return max(median, _EPS_BW)


def _gaussian_kernel(left: np.ndarray, right: np.ndarray, bandwidth: float) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_sq = np.einsum("ij,ij->i", left, left)
    right_sq = np.einsum("ij,ij->i", right, right)
    dist_sq = left_sq[:, None] + right_sq[None, :] - 2.0 * left @ right.T
    dist_sq = np.maximum(dist_sq, 0.0)
    denom = 2.0 * bandwidth * bandwidth
    return np.exp(-dist_sq / denom)


@dataclass
class _KernelRidgeSurrogate:
    centers: np.ndarray
    coefficients: np.ndarray
    intercept: float
    bandwidth: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        kernel = _gaussian_kernel(np.asarray(X, dtype=np.float64), self.centers, self.bandwidth)
        return self.intercept + kernel @ self.coefficients

    def input_gradient(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        kernel = _gaussian_kernel(X, self.centers, self.bandwidth)
        weighted = kernel * self.coefficients.reshape(1, -1)
        # df/dx = -1/sigma^2 * sum_j c_j K_j (x - c_j)
        delta = X[:, None, :] - self.centers[None, :, :]
        grad = -np.einsum("ij,ijk->ik", weighted, delta) / (self.bandwidth * self.bandwidth)
        return grad


def _fit_kernel_ridge(
    X: np.ndarray,
    y: np.ndarray,
    bandwidth: float,
    penalty: float,
    rng: np.random.Generator,
) -> _KernelRidgeSurrogate:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = X.shape[0]
    intercept = float(y.mean()) if n else 0.0
    centered = y - intercept
    if n > _NYSTROM_TRIGGER:
        n_centers = min(_NYSTROM_CENTERS, n)
        pick = rng.choice(n, size=n_centers, replace=False)
        centers = X[pick]
        k_nc = _gaussian_kernel(X, centers, bandwidth)
        k_cc = _gaussian_kernel(centers, centers, bandwidth)
        gram = k_nc.T @ k_nc + penalty * k_cc
        gram.flat[:: n_centers + 1] += 1e-10
        rhs = k_nc.T @ centered
        coefficients = np.linalg.solve(gram, rhs)
        return _KernelRidgeSurrogate(centers, coefficients, intercept, bandwidth)
    kernel = _gaussian_kernel(X, X, bandwidth)
    system = kernel.copy()
    system.flat[:: n + 1] += penalty
    coefficients = np.linalg.solve(system, centered)
    return _KernelRidgeSurrogate(X.copy(), coefficients, intercept, bandwidth)


def _empirical_cdf_average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = values.size
    if n == 0:
        return values
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        average = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = average
        i = j
    return ranks / n


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (matrix + matrix.T)


def _matrix_sqrt_pair(metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(_symmetrize(metric))
    evals = np.clip(evals, 1e-15, None)
    sqrt = (evecs * np.sqrt(evals)) @ evecs.T
    inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return _symmetrize(sqrt), _symmetrize(inv_sqrt)


def _l_hop_neighbors(src: int, adjacency: list[set[int]], hop_count: int) -> set[int]:
    visited = {src}
    frontier = {src}
    for _ in range(hop_count):
        nxt: set[int] = set()
        for node in frontier:
            nxt.update(adjacency[node])
        nxt -= visited
        if not nxt:
            break
        visited.update(nxt)
        frontier = nxt
    return visited


def _draw_gaussian(
    mu: np.ndarray,
    cov: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    cov = _symmetrize(cov)
    evals, evecs = np.linalg.eigh(cov)
    if np.isfinite(evals).all() and float(np.min(evals)) > 1e-12:
        return rng.multivariate_normal(mu, cov, size=count)
    evals = np.clip(evals, 0.0, None)
    if not np.any(evals > 0.0):
        return np.repeat(mu.reshape(1, -1), count, axis=0)
    noise = rng.standard_normal((count, evals.size)) * np.sqrt(evals)
    return mu + noise @ evecs.T


def _select_farthest(accepted: np.ndarray, budget: int, anchors: np.ndarray) -> np.ndarray:
    if accepted.shape[0] <= budget:
        return accepted
    nearest = NearestNeighbors(n_neighbors=1).fit(anchors)
    distances = nearest.kneighbors(accepted)[0].reshape(-1)
    first = int(np.argmax(distances))
    selected = [accepted[first]]
    remaining = np.delete(accepted, first, axis=0)
    while len(selected) < budget and remaining.shape[0] > 0:
        base = np.vstack([anchors, np.asarray(selected)])
        min_dist = NearestNeighbors(n_neighbors=1).fit(base).kneighbors(remaining)[0].reshape(-1)
        pick = int(np.argmax(min_dist))
        selected.append(remaining[pick])
        remaining = np.delete(remaining, pick, axis=0)
    return np.asarray(selected)


def _quantile_strata(y: np.ndarray, n_splits: int) -> np.ndarray | None:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = y.size
    n_bins = int(min(n_splits, max(2, n // n_splits)))
    if n_bins < 2:
        return None
    try:
        edges = np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1))
    except ValueError:
        return None
    edges = np.unique(edges)
    if edges.size < 3:
        return None
    bins = np.digitize(y, edges[1:-1], right=True)
    _, counts = np.unique(bins, return_counts=True)
    if counts.min() < n_splits:
        return None
    return bins.astype(int)


class PredictiveMetricAugmenter:
    """Predictive-metric GraphCal with capped error-coupled budgets."""

    def __init__(
        self,
        n_folds: int = _N_FOLDS,
        lambda_sur: float = _LAMBDA_SUR,
        eta0: float = _ETA0,
        alpha_y: float = _ALPHA_Y,
        kappa: float = _KAPPA,
        b_max: int = _B_MAX,
        gamma: float = _GAMMA,
        hop_count: int = _HOP_COUNT,
        max_hops: int = _MAX_HOPS,
        lambda_scr: float = _LAMBDA_SCR,
        delta_u: float = _DELTA_U,
        random_state: int = 42,
    ) -> None:
        self.n_folds = int(n_folds)
        self.lambda_sur = float(lambda_sur)
        self.eta0 = float(eta0)
        self.alpha_y = float(alpha_y)
        self.kappa = float(kappa)
        self.b_max = int(b_max)
        self.gamma = float(gamma)
        self.hop_count = int(hop_count)
        self.max_hops = int(max_hops)
        self.lambda_scr = float(lambda_scr)
        self.delta_u = float(delta_u)
        self.seed = int(random_state)

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cat_mask: np.ndarray | None = None,
    ) -> GraphCalResult:
        X_raw = _as_2d_float_or_object(X)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_raw.shape[0] != y.size or y.size < 3:
            raise ValueError("PredictiveMetricAugmenter requires at least three paired rows")
        if not np.isfinite(y).all():
            raise ValueError("PredictiveMetricAugmenter targets must be finite")
        if not 0 < self.alpha_y <= 1:
            raise ValueError("Invalid target weight")
        if self.kappa <= 0 or self.gamma < 1 or self.b_max < 1:
            raise ValueError("Invalid budget, over-generation or cap")
        if not 1 <= self.hop_count <= self.max_hops:
            raise ValueError("Hop count must lie between one and max_hops")

        rng = np.random.default_rng(self.seed)
        n, d = X_raw.shape
        cat_idx = _normalize_cat_mask(cat_mask, d)
        encoded, cat_already_encoded = _encode_full_fitting(X_raw, y, cat_idx)
        if not np.isfinite(encoded).all():
            raise ValueError("Encoded predictors must be finite")

        side = GraphCalAugmenter(random_state=self.seed)
        side.fit_transform(encoded, y)
        self.sparse_indices_euclidean_ = np.array(side.sparse_indices_, dtype=int, copy=True)
        self.reference_z_euclidean_ = np.array(side.reference_z_, dtype=np.float64, copy=True)

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        Xn = x_scaler.fit_transform(encoded)
        yn = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)
        s_x = np.asarray(x_scaler.scale_, dtype=np.float64).copy()
        s_x[~np.isfinite(s_x) | (s_x <= 0.0)] = 1.0
        s_y = float(y_scaler.scale_[0])
        if not np.isfinite(s_y) or s_y <= 0.0:
            s_y = 1.0

        oof_error, gradients = self._cross_fit_surrogate(
            X_raw, encoded, y, cat_idx, cat_already_encoded, s_x, s_y, rng,
        )
        metric = _build_metric(gradients, d, self.eta0)
        sqrt_m, inv_sqrt_m = _matrix_sqrt_pair(metric)
        u = np.column_stack((Xn @ sqrt_m.T, self.alpha_y * yn))
        p = int(u.shape[1])
        k = min(int(math.ceil(2.0 * math.sqrt(n))), 50)
        k = max(2, min(k, n - 1))
        knn_dists, knn_idxs = _neighbor_tables(u, k)
        mean_dist = np.mean(knn_dists, axis=1)
        rho = 1.0 / (mean_dist + _EPS)
        q_sp = 1.0 - _empirical_cdf_average_ranks(rho)
        q_err = _empirical_cdf_average_ranks(oof_error)
        q_tail = np.abs(2.0 * _empirical_cdf_average_ranks(y) - 1.0)
        priority = _W_SP * q_sp + _W_ERR * q_err + _W_TAIL * q_tail
        tau_pri = float(np.percentile(priority, _PRIORITY_PERCENTILE, method="linear"))
        eligible = np.flatnonzero(priority > tau_pri)
        budgets = np.zeros(n, dtype=int)
        denom = max(1.0 - tau_pri, _EPS)
        for i in eligible:
            raw = math.ceil(self.kappa * (priority[i] - tau_pri) / denom)
            budgets[i] = int(min(max(raw, 0), self.b_max))

        self.M_ = np.array(metric, dtype=np.float64, copy=True)
        self.M_sqrt_ = np.array(sqrt_m, dtype=np.float64, copy=True)
        self.M_inv_sqrt_ = np.array(inv_sqrt_m, dtype=np.float64, copy=True)
        self.x_scaler_ = x_scaler
        self.y_scaler_ = y_scaler
        self.reference_u_ = np.array(u, dtype=np.float64, copy=True)
        self.reference_x_tilde_ = np.array(Xn, dtype=np.float64, copy=True)
        self.oof_error_ = np.array(oof_error, dtype=np.float64, copy=True)
        self.gradients_ = np.array(gradients, dtype=np.float64, copy=True)
        self.priority_ = np.array(priority, dtype=np.float64, copy=True)
        self.budgets_ = np.array(budgets, dtype=int, copy=True)
        self.sparse_indices_ = np.array(eligible, dtype=int, copy=True)
        self.k_ = int(k)
        self.tau_pri_ = tau_pri
        self.encoded_X_ = np.array(encoded, dtype=np.float64, copy=True)

        diagnostics: dict[str, Any] = {
            "k": int(k),
            "tau_pri": tau_pri,
            "joint_dimension": p,
            "required_neighborhood": int(2 * p),
            "max_hops": int(self.max_hops),
            "num_sparse_nodes": int(eligible.size),
            "num_generated": 0,
            "num_accepted": 0,
            "anchors_below_2p": 0,
            "max_hops_used": 0,
            "augmentation_ratio": 0.0,
            "metric_trace": float(np.trace(metric)),
            "budget_max": int(budgets.max()) if budgets.size else 0,
            "n_euclidean_sparse": int(self.sparse_indices_euclidean_.size),
        }
        if eligible.size == 0 or int(budgets[eligible].sum()) == 0:
            return GraphCalResult(np.array(encoded, copy=True), y.copy(), diagnostics)

        adjacency: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            for j in knn_idxs[i]:
                j_int = int(j)
                adjacency[i].add(j_int)
                adjacency[j_int].add(i)

        generated_x: list[np.ndarray] = []
        generated_y: list[float] = []
        generated_u: list[np.ndarray] = []
        num_generated = 0
        num_accepted = 0
        below_2p = 0
        max_hops_used = 0
        required = 2 * p
        order = eligible[np.argsort(-priority[eligible], kind="stable")]

        for i in order:
            budget = int(budgets[i])
            if budget <= 0:
                continue
            candidate_count = int(math.ceil(self.gamma * budget))
            hop = self.hop_count
            neighborhood = _l_hop_neighbors(int(i), adjacency, hop)
            while len(neighborhood) < required and hop < self.max_hops:
                hop += 1
                neighborhood = _l_hop_neighbors(int(i), adjacency, hop)
            max_hops_used = max(max_hops_used, hop)
            if len(neighborhood) < required:
                below_2p += 1

            neigh_idx = np.array(sorted(neighborhood), dtype=int)
            u_local = u[neigh_idx]
            mu = np.mean(u_local, axis=0)
            cov = scaled_identity_ledoit_wolf(u_local)
            samples = _draw_gaussian(mu, cov, candidate_count, rng)
            num_generated += candidate_count
            accepted: list[np.ndarray] = []
            scale_i = max(float(mean_dist[i]), _EPS_DIST)
            for cand in samples:
                if not self._passes_local_screen(cand, u[i], scale_i, u, Xn, k):
                    continue
                accepted.append(cand)
            if not accepted:
                continue
            previous = np.vstack(generated_u) if generated_u else np.empty((0, p))
            selected = _select_farthest(np.asarray(accepted), budget, np.vstack((u, previous)))
            num_accepted += selected.shape[0]
            for row in selected:
                u_x = row[:-1]
                u_y = float(row[-1])
                x_tilde = inv_sqrt_m @ u_x
                y_tilde = u_y / max(self.alpha_y, 1e-12)
                x_back = x_scaler.inverse_transform(x_tilde.reshape(1, -1)).reshape(-1)
                y_back = float(y_scaler.inverse_transform(np.array([[y_tilde]]))[0, 0])
                generated_x.append(x_back)
                generated_y.append(y_back)
                generated_u.append(row)

        if generated_x:
            X_aug = np.vstack([encoded, np.asarray(generated_x, dtype=np.float64)])
            y_aug = np.concatenate([y, np.asarray(generated_y, dtype=np.float64)])
        else:
            X_aug = encoded.copy()
            y_aug = y.copy()
        diagnostics.update({
            "num_generated": int(num_generated),
            "num_accepted": int(num_accepted),
            "anchors_below_2p": int(below_2p),
            "max_hops_used": int(max_hops_used),
            "augmentation_ratio": float((len(y_aug) - len(y)) / max(len(y), 1)),
            "budget_max": int(self.budgets_.max()) if self.budgets_.size else 0,
        })
        return GraphCalResult(X_aug, y_aug, diagnostics)

    def _cross_fit_surrogate(
        self,
        X_raw: np.ndarray,
        encoded: np.ndarray,
        y: np.ndarray,
        cat_idx: np.ndarray,
        cat_already_encoded: bool,
        s_x: np.ndarray,
        s_y: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        n, d = encoded.shape
        n_splits = min(self.n_folds, n)
        n_splits = max(2, n_splits) if n >= 2 else 1
        folds = _iter_folds(encoded, y, n_splits, self.seed)
        oof_error = np.zeros(n, dtype=np.float64)
        gradients = np.zeros((n, d), dtype=np.float64)
        assigned = np.zeros(n, dtype=bool)
        for train_idx, test_idx in folds:
            prep = _FoldPreprocessor(cat_idx, cat_already_encoded)
            x_train_imp, y_train = prep.fit_transform_train(X_raw[train_idx], y[train_idx], encoded[train_idx])
            x_test_imp = prep.transform(X_raw[test_idx], encoded[test_idx])
            mu_x = x_train_imp.mean(axis=0)
            scale_x = _positive_scale(x_train_imp)
            mu_y = float(y_train.mean())
            scale_y = _positive_scalar_scale(y_train)
            x_train = _standardize(x_train_imp, mu_x, scale_x)
            x_test = _standardize(x_test_imp, mu_x, scale_x)
            y_train_std = (y_train - mu_y) / scale_y
            y_test_std = (y[test_idx] - mu_y) / scale_y
            bandwidth = _pairwise_median_distance(x_train)
            surrogate = _fit_kernel_ridge(
                x_train, y_train_std, bandwidth, self.lambda_sur, rng,
            )
            pred = surrogate.predict(x_test)
            oof_error[test_idx] = (scale_y / s_y) * np.abs(y_test_std - pred)
            fold_grad = surrogate.input_gradient(x_test)
            align = s_x / scale_x
            # fold_grad already carries the kernel derivative sign in eq. rev3-grad.
            gradients[test_idx] = (scale_y / s_y) * fold_grad * align.reshape(1, -1)
            assigned[test_idx] = True
        if not np.all(assigned):
            raise RuntimeError("Cross-fitting left rows without an out-of-fold prediction")
        return oof_error, gradients

    def _passes_local_screen(
        self,
        cand_u: np.ndarray,
        anchor_u: np.ndarray,
        scale_i: float,
        reference_u: np.ndarray,
        reference_x: np.ndarray,
        k: int,
    ) -> bool:
        cand_u = np.asarray(cand_u, dtype=np.float64).reshape(-1)
        if float(np.linalg.norm(cand_u - anchor_u)) > self.delta_u * scale_i:
            return False
        distances = np.linalg.norm(reference_u - cand_u.reshape(1, -1), axis=1)
        idx = k_nearest_indices(distances, k)
        x_local = reference_x[idx]
        y_local = reference_u[idx, -1]
        model = Ridge(alpha=self.lambda_scr, fit_intercept=True)
        model.fit(x_local, y_local)
        x_star = self.M_inv_sqrt_ @ cand_u[:-1]
        y_hat = float(model.predict(x_star.reshape(1, -1))[0])
        resid = y_local - model.predict(x_local)
        sigma = max(float(np.std(resid, ddof=0)), _SIGMA_FLOOR)
        return abs(float(cand_u[-1]) - y_hat) <= _SIGMA_MULT * sigma


def _as_2d_float_or_object(X: np.ndarray) -> np.ndarray:
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("PredictiveMetricAugmenter requires a two-dimensional feature matrix")
    if array.dtype == object or array.dtype.kind in {"U", "S"}:
        return array
    return np.asarray(array, dtype=np.float64)


def _normalize_cat_mask(cat_mask: np.ndarray | None, d: int) -> np.ndarray:
    if cat_mask is None:
        return np.zeros(d, dtype=bool)
    mask = np.asarray(cat_mask)
    if mask.dtype == bool:
        if mask.size != d:
            raise ValueError("cat_mask length must match the feature dimension")
        return mask.reshape(-1)
    idx = np.asarray(mask, dtype=int).reshape(-1)
    out = np.zeros(d, dtype=bool)
    if idx.size and (idx.min() < 0 or idx.max() >= d):
        raise ValueError("cat_mask indices are out of range")
    out[idx] = True
    return out


def _encode_full_fitting(
    X_raw: np.ndarray,
    y: np.ndarray,
    cat_idx: np.ndarray,
) -> tuple[np.ndarray, bool]:
    n, d = X_raw.shape
    encoded = np.empty((n, d), dtype=np.float64)
    cat_already_encoded = True
    for j in range(d):
        column = X_raw[:, j]
        if cat_idx[j] and _looks_raw_categorical(column):
            cat_already_encoded = False
            keys = _category_keys(column)
            values, _, _ = _loo_smoothed_encoding(keys, y)
            encoded[:, j] = values
        else:
            numeric = np.asarray(column, dtype=np.float64)
            encoded[:, j] = _median_impute(numeric, _column_median(numeric))
    if not np.any(cat_idx):
        cat_already_encoded = True
    elif cat_already_encoded:
        for j in np.flatnonzero(cat_idx):
            if _looks_raw_categorical(X_raw[:, j]):
                cat_already_encoded = False
                break
    return encoded, bool(cat_already_encoded)


class _FoldPreprocessor:
    def __init__(self, cat_idx: np.ndarray, cat_already_encoded: bool) -> None:
        self.cat_idx = np.asarray(cat_idx, dtype=bool)
        self.cat_already_encoded = bool(cat_already_encoded)
        self.medians_: dict[int, float] = {}
        self.mappings_: dict[int, dict[str, float]] = {}
        self.defaults_: dict[int, float] = {}

    def fit_transform_train(
        self,
        X_raw: np.ndarray,
        y: np.ndarray,
        encoded_fallback: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n, d = encoded_fallback.shape
        out = np.empty((n, d), dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        for j in range(d):
            if self.cat_idx[j] and not self.cat_already_encoded:
                keys = _category_keys(X_raw[:, j])
                values, mapping, default = _loo_smoothed_encoding(keys, y)
                self.mappings_[j] = mapping
                self.defaults_[j] = default
                out[:, j] = values
            else:
                source = encoded_fallback[:, j] if self.cat_already_encoded or X_raw.dtype != object else X_raw[:, j]
                numeric = np.asarray(source, dtype=np.float64)
                median = _column_median(numeric)
                self.medians_[j] = median
                out[:, j] = _median_impute(numeric, median)
        return out, y

    def transform(self, X_raw: np.ndarray, encoded_fallback: np.ndarray) -> np.ndarray:
        n, d = encoded_fallback.shape
        out = np.empty((n, d), dtype=np.float64)
        for j in range(d):
            if self.cat_idx[j] and not self.cat_already_encoded:
                keys = _category_keys(X_raw[:, j])
                out[:, j] = _apply_category_mapping(keys, self.mappings_[j], self.defaults_[j])
            else:
                source = encoded_fallback[:, j] if self.cat_already_encoded or np.asarray(X_raw).dtype != object else X_raw[:, j]
                numeric = np.asarray(source, dtype=np.float64)
                out[:, j] = _median_impute(numeric, self.medians_[j])
        return out


def _iter_folds(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_splits = min(n_splits, X.shape[0])
    if n_splits < 2:
        idx = np.arange(X.shape[0])
        return [(idx, idx)]
    strata = _quantile_strata(y, n_splits)
    if strata is not None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(train, test) for train, test in splitter.split(X, strata)]
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train, test) for train, test in splitter.split(X)]


def _build_metric(gradients: np.ndarray, d: int, eta0: float) -> np.ndarray:
    gradients = np.asarray(gradients, dtype=np.float64)
    norms = np.linalg.norm(gradients, axis=1)
    clip = float(np.percentile(norms, _CLIP_PERCENTILE, method="linear"))
    scale = np.minimum(1.0, clip / np.maximum(norms, _EPS))
    clipped = gradients * scale.reshape(-1, 1)
    ghat = (clipped.T @ clipped) / max(gradients.shape[0], 1)
    ghat = _symmetrize(ghat)
    trace = float(np.trace(ghat))
    if not np.isfinite(trace) or trace <= _EPS:
        return np.eye(d, dtype=np.float64)
    metric = (1.0 - eta0) * (d / max(trace, _EPS)) * ghat + eta0 * np.eye(d)
    return _symmetrize(metric)
