"""Revision 3: inverse-regression predictive metric for GraphCal.

Leave-self-out response neighborhoods yield first-moment and even-moment
matrices. Their equal mixture is trace-normalized and mixed with the
identity, then GraphCal's inherited graph, budgets, Ledoit-Wolf proposals,
screens, and farthest-point retention run in the resulting u-space.
Euclidean joint-sparse evaluation stays frozen on a side GraphCal fit.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .augmenter import (
    GraphCalAugmenter,
    GraphCalResult,
    _neighbor_tables,
    k_nearest_indices,
    scaled_identity_ledoit_wolf,
)


VARIANT_ID = "graphcal_invmetric"

_EPS = 1e-12
_EPS_S = 1e-8
_ALPHA_Y = 1.0
_Q_PERCENTILE = 30.0
_KAPPA = 2.0
_GAMMA = 1.5
_DELTA = 2.0
_HOP_COUNT = 2
_MAX_HOPS = 4
_RESIDUAL_MULT = 3.0


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (matrix + matrix.T)


def _matrix_sqrt_pair(metric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(_symmetrize(metric))
    evals = np.clip(evals, 1e-15, None)
    sqrt = (evecs * np.sqrt(evals)) @ evecs.T
    inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return _symmetrize(sqrt), _symmetrize(inv_sqrt)


def _graphcal_k(n: int) -> int:
    k = min(int(math.ceil(2.0 * math.sqrt(n))), 50)
    return max(2, min(k, n - 1))


def _standardize_absolute(x_tilde: np.ndarray) -> np.ndarray:
    """Standardized |x_tilde| with the inherited 1e-8 scale floor."""
    absolute = np.abs(np.asarray(x_tilde, dtype=np.float64))
    mean = absolute.mean(axis=0)
    scale = absolute.std(axis=0, ddof=0)
    out = np.zeros_like(absolute)
    usable = np.isfinite(scale) & (scale > _EPS_S)
    out[:, usable] = (absolute[:, usable] - mean[usable]) / scale[usable]
    return out


def _response_neighbor_means(
    y_tilde: np.ndarray,
    x_tilde: np.ndarray,
    a_tilde: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice means of x_tilde and a_tilde over N_k^y(i)."""
    y_col = np.asarray(y_tilde, dtype=np.float64).reshape(-1, 1)
    _, y_idx = _neighbor_tables(y_col, k)
    m_x = np.mean(x_tilde[y_idx], axis=1)
    m_a = np.mean(a_tilde[y_idx], axis=1)
    return m_x, m_a


def _inverse_metric(m_x: np.ndarray, m_a: np.ndarray) -> np.ndarray:
    n, d = m_x.shape
    b1 = (m_x.T @ m_x) / float(n)
    b2 = np.diag(np.mean(m_a * m_a, axis=0))
    mixture = 0.5 * b1 + 0.5 * b2
    mixture = _symmetrize(mixture)
    trace = float(np.trace(mixture))
    if not np.isfinite(trace) or trace <= _EPS:
        return np.eye(d, dtype=np.float64)
    metric = 0.5 * (d / trace) * mixture + 0.5 * np.eye(d, dtype=np.float64)
    return _symmetrize(metric)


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


def _passes_u_screens(
    cand: np.ndarray,
    reference_u: np.ndarray,
    train_mean_dist: np.ndarray,
    k: int,
    delta: float,
    residual_mult: float,
) -> bool:
    cand = np.asarray(cand, dtype=np.float64).reshape(-1)
    distances = np.linalg.norm(reference_u - cand, axis=1)
    idx = k_nearest_indices(distances, k)
    scale = float(np.median(train_mean_dist))
    if float(distances[idx].mean()) > delta * max(scale, _EPS):
        return False
    x_local = reference_u[idx, :-1]
    y_local = reference_u[idx, -1]
    model = LinearRegression().fit(x_local, y_local)
    y_hat = float(model.predict(cand[:-1].reshape(1, -1))[0])
    resid = y_local - model.predict(x_local)
    resid_std = float(np.std(resid) + _EPS_S)
    return abs(float(cand[-1]) - y_hat) <= residual_mult * resid_std


class InverseMetricAugmenter:
    """GraphCal in inverse-regression predictive coordinates."""

    def __init__(
        self,
        k: int | None = None,
        q_percentile: float = _Q_PERCENTILE,
        hop_count: int = _HOP_COUNT,
        kappa: float = _KAPPA,
        gamma: float = _GAMMA,
        delta: float = _DELTA,
        alpha_y: float = _ALPHA_Y,
        max_hops: int = _MAX_HOPS,
        residual_sigma_mult: float = _RESIDUAL_MULT,
        random_state: int = 42,
    ) -> None:
        self.k = k
        self.q_percentile = float(q_percentile)
        self.hop_count = int(hop_count)
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.alpha_y = float(alpha_y)
        self.max_hops = int(max_hops)
        self.residual_sigma_mult = float(residual_sigma_mult)
        self.seed = int(random_state)

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cat_mask: np.ndarray | None = None,
    ) -> GraphCalResult:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 3:
            raise ValueError("InverseMetricAugmenter requires at least three paired rows")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("InverseMetricAugmenter inputs must be finite")
        if not 0 < self.alpha_y <= 1 or not 0 < self.q_percentile < 100:
            raise ValueError("Invalid target weight or sparsity percentile")
        if self.kappa <= 0 or self.gamma < 1 or self.delta <= 0:
            raise ValueError("Invalid budget, over-generation or distance tolerance")
        if not 1 <= self.hop_count <= self.max_hops:
            raise ValueError("Hop count must lie between one and max_hops")
        n, d = X.shape
        if cat_mask is not None:
            mask = np.asarray(cat_mask)
            if mask.dtype == bool:
                if mask.size != d:
                    raise ValueError("cat_mask length must match the feature dimension")
            else:
                idx = np.asarray(mask, dtype=int).reshape(-1)
                if idx.size and (idx.min() < 0 or idx.max() >= d):
                    raise ValueError("cat_mask indices are out of range")

        rng = np.random.default_rng(self.seed)
        k = int(self.k) if self.k is not None else _graphcal_k(n)
        k = max(2, min(k, n - 1))

        side = GraphCalAugmenter(random_state=self.seed)
        side.fit_transform(X, y)
        self.sparse_indices_euclidean_ = np.array(side.sparse_indices_, dtype=int, copy=True)
        self.reference_z_euclidean_ = np.array(side.reference_z_, dtype=np.float64, copy=True)

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        x_tilde = x_scaler.fit_transform(X)
        y_tilde = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)
        a_tilde = _standardize_absolute(x_tilde)
        m_x, m_a = _response_neighbor_means(y_tilde, x_tilde, a_tilde, k)
        metric = _inverse_metric(m_x, m_a)
        sqrt_m, inv_sqrt_m = _matrix_sqrt_pair(metric)
        u = np.column_stack((x_tilde @ sqrt_m.T, self.alpha_y * y_tilde))
        p = int(u.shape[1])
        knn_dists, knn_idxs = _neighbor_tables(u, k)
        mean_dist = np.mean(knn_dists, axis=1)
        density = 1.0 / (mean_dist + _EPS)
        tau = float(np.percentile(density, self.q_percentile, method="linear"))
        sparse_indices = np.flatnonzero(density < tau)

        self.M_ = np.array(metric, dtype=np.float64, copy=True)
        self.M_sqrt_ = np.array(sqrt_m, dtype=np.float64, copy=True)
        self.M_inv_sqrt_ = np.array(inv_sqrt_m, dtype=np.float64, copy=True)
        self.x_scaler_ = x_scaler
        self.y_scaler_ = y_scaler
        self.reference_u_ = np.array(u, dtype=np.float64, copy=True)
        self.reference_x_tilde_ = np.array(x_tilde, dtype=np.float64, copy=True)
        self.a_tilde_ = np.array(a_tilde, dtype=np.float64, copy=True)
        self.m_x_ = np.array(m_x, dtype=np.float64, copy=True)
        self.m_a_ = np.array(m_a, dtype=np.float64, copy=True)
        self.density_ = np.array(density, dtype=np.float64, copy=True)
        self.sparse_indices_ = np.array(sparse_indices, dtype=int, copy=True)
        self.k_ = int(k)
        self.tau_ = tau
        self.train_mean_dist_ = np.array(mean_dist, dtype=np.float64, copy=True)

        diagnostics: dict[str, Any] = {
            "variant": VARIANT_ID,
            "k": int(k),
            "tau": tau,
            "joint_dimension": p,
            "required_neighborhood": int(2 * p),
            "max_hops": int(self.max_hops),
            "num_sparse_nodes": int(sparse_indices.size),
            "num_generated": 0,
            "num_accepted": 0,
            "anchors_below_2p": 0,
            "max_hops_used": 0,
            "augmentation_ratio": 0.0,
            "metric_trace": float(np.trace(metric)),
            "n_euclidean_sparse": int(self.sparse_indices_euclidean_.size),
        }
        if sparse_indices.size == 0:
            return GraphCalResult(X.copy(), y.copy(), diagnostics)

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

        for i in sparse_indices[np.argsort(density[sparse_indices], kind="stable")]:
            rho_i = float(density[i])
            budget = int(math.ceil(self.kappa * max(0.0, (tau - rho_i) / max(tau, _EPS))))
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
            for cand in samples:
                if not _passes_u_screens(
                    cand, u, mean_dist, k, self.delta, self.residual_sigma_mult,
                ):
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
                x_star = inv_sqrt_m @ u_x
                y_star = u_y / max(self.alpha_y, _EPS)
                x_back = x_scaler.inverse_transform(x_star.reshape(1, -1)).reshape(-1)
                y_back = float(y_scaler.inverse_transform(np.array([[y_star]]))[0, 0])
                generated_x.append(x_back)
                generated_y.append(y_back)
                generated_u.append(row)

        if generated_x:
            X_aug = np.vstack([X, np.asarray(generated_x, dtype=np.float64)])
            y_aug = np.concatenate([y, np.asarray(generated_y, dtype=np.float64)])
        else:
            X_aug = X.copy()
            y_aug = y.copy()
        diagnostics.update({
            "num_generated": int(num_generated),
            "num_accepted": int(num_accepted),
            "anchors_below_2p": int(below_2p),
            "max_hops_used": int(max_hops_used),
            "augmentation_ratio": float((len(y_aug) - len(y)) / max(len(y), 1)),
        })
        return GraphCalResult(X_aug, y_aug, diagnostics)
