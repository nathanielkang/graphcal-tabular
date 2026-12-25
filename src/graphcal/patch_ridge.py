"""Distance-capped graph patches with conditional ridge targets.

Revision generator that keeps the joint graph, sparsity anchors, and
integer budgets of GraphCal, then synthesizes numerical coordinates by
simplex interpolation or a bounded outward step, copies categorical
coordinates from the anchor, and assigns targets from a locally weighted
ridge mean plus a proximity-centered in-patch residual.
"""
from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from .augmenter import GraphCalResult, _neighbor_tables


VARIANT_ID = "graphcal_patch_ridge"

_EPS = 1e-12
_EPS_H = 1e-6
_EPS_S = 1e-8
_N3 = 3
_L_MAX = 2
_ETA_CAP = 2.5
_M_MIN = 4
_S0 = 3
_ALPHA_DIR = 1.0
_LAMBDA_REG = 0.1
_H_MAX = 0.85
_RHO_GATE = 0.90
_ETA_ACC = 3.0
_ATTEMPT_MULT = 5
_Q_PERCENTILE = 30.0
_KAPPA = 2.0
_ALPHA_Y = 1.0


def _symmetrized_adjacency(knn_idx: np.ndarray, knn_dist: np.ndarray, points: np.ndarray):
    n = knn_idx.shape[0]
    adjacency: list[set[int]] = [set() for _ in range(n)]
    weights: list[dict[int, float]] = [dict() for _ in range(n)]
    for i in range(n):
        for t, j in enumerate(knn_idx[i]):
            j_int = int(j)
            length = float(knn_dist[i, t])
            if not np.isfinite(length):
                length = float(np.linalg.norm(points[i] - points[j_int]))
            adjacency[i].add(j_int)
            adjacency[j_int].add(i)
            prev_ij = weights[i].get(j_int)
            if prev_ij is None or length < prev_ij:
                weights[i][j_int] = length
                weights[j_int][i] = length
    return adjacency, weights


def _hop_and_path(src: int, adjacency: list[set[int]], weights: list[dict[int, float]], l_max: int):
    n = len(adjacency)
    hop = np.full(n, np.inf)
    hop[src] = 0.0
    frontier = deque([src])
    while frontier:
        u = frontier.popleft()
        next_hop = hop[u] + 1.0
        if next_hop > l_max:
            continue
        for v in adjacency[u]:
            if hop[v] > next_hop:
                hop[v] = next_hop
                frontier.append(v)

    dist = np.full(n, np.inf)
    dist[src] = 0.0
    heap: list[tuple[float, int]] = [(0.0, src)]
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u]:
            continue
        for v, length in weights[u].items():
            cand = d_u + float(length)
            if cand < dist[v]:
                dist[v] = cand
                heapq.heappush(heap, (cand, v))
    return hop, dist


def _capped_patch(
    src: int,
    hop: np.ndarray,
    path: np.ndarray,
    r_loc: float,
    k: int,
    l_max: int,
    eta_cap: float,
) -> np.ndarray:
    cap = eta_cap * r_loc
    members = np.flatnonzero((hop <= l_max) & (path <= cap + 1e-15))
    if members.size == 0:
        return np.array([src], dtype=int)
    if members.size <= k:
        return np.sort(members.astype(int))
    others = members[members != src]
    order = np.lexsort((others, path[others]))
    keep = np.concatenate(([src], others[order[: max(k - 1, 0)]]))
    return np.sort(keep.astype(int))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return float(np.median(values))
    cdf = np.cumsum(w)
    idx = int(np.searchsorted(cdf, 0.5 * total, side="left"))
    idx = min(max(idx, 0), v.size - 1)
    return float(v[idx])


def _weighted_ridge(
    x_num: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    lam: float,
) -> dict[str, np.ndarray | float]:
    """Unpenalized-intercept weighted ridge on numerical coordinates."""
    x_num = np.asarray(x_num, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    m, d_num = x_num.shape
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        w = np.full(m, 1.0 / max(m, 1))
    else:
        w = w / w_sum
    x_bar = w @ x_num
    y_bar = float(w @ y)
    xc = x_num - x_bar
    yc = y - y_bar
    if m < d_num:
        sqrt_w = np.sqrt(np.maximum(w, 0.0))
        gram = (sqrt_w[:, None] * xc) @ (sqrt_w[:, None] * xc).T
        gram.flat[:: m + 1] += lam
        dual = np.linalg.solve(gram, sqrt_w * yc)
        beta = xc.T @ (sqrt_w * dual)
        fitted_c = xc @ beta
        # Slope smoother X (X^T W X + lam I)^{-1} X^T W via the m x m Gram.
        slope_map = (xc @ xc.T) * sqrt_w[None, :]
        hat_slope = slope_map @ np.linalg.solve(gram, np.diag(sqrt_w))
    else:
        gram = xc.T @ (w[:, None] * xc)
        gram.flat[:: d_num + 1] += lam
        beta = np.linalg.solve(gram, xc.T @ (w * yc))
        fitted_c = xc @ beta
        hat_slope = xc @ np.linalg.solve(gram, (w[:, None] * xc).T)
    hat = np.outer(np.ones(m), w) + hat_slope
    leverage = np.clip(np.diag(hat).copy(), 0.0, 1.0)
    fitted = y_bar + fitted_c
    residual = y - fitted
    return {
        "beta": beta,
        "x_bar": x_bar,
        "y_bar": y_bar,
        "fitted": fitted,
        "residual": residual,
        "leverage": leverage,
        "weights": w,
    }


def _predict_ridge(x_query: np.ndarray, fit: dict[str, np.ndarray | float]) -> float:
    x_query = np.asarray(x_query, dtype=np.float64).reshape(-1)
    beta = np.asarray(fit["beta"], dtype=np.float64)
    x_bar = np.asarray(fit["x_bar"], dtype=np.float64)
    return float(fit["y_bar"] + beta @ (x_query - x_bar))


def _kernel_weights(x_num: np.ndarray, center: np.ndarray, bandwidth: float) -> np.ndarray:
    delta = x_num - np.asarray(center, dtype=np.float64).reshape(1, -1)
    sq = np.einsum("ij,ij->i", delta, delta)
    phi = np.exp(-sq / (2.0 * bandwidth * bandwidth))
    total = float(phi.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(x_num.shape[0], 1.0 / max(x_num.shape[0], 1))
    return phi / total


class PatchRidgeAugmenter:
    """Distance-capped patch generator with numerical ridge targets."""

    def __init__(
        self,
        k: int | None = None,
        q_percentile: float = _Q_PERCENTILE,
        kappa: float = _KAPPA,
        alpha_y: float = _ALPHA_Y,
        l_max: int = _L_MAX,
        eta_cap: float = _ETA_CAP,
        m_min: int = _M_MIN,
        partner_count: int = _S0,
        lambda_reg: float = _LAMBDA_REG,
        h_max: float = _H_MAX,
        rho_gate: float = _RHO_GATE,
        eta_acc: float = _ETA_ACC,
        random_state: int = 42,
    ) -> None:
        self.k = k
        self.q_percentile = q_percentile
        self.kappa = kappa
        self.alpha_y = alpha_y
        self.l_max = l_max
        self.eta_cap = eta_cap
        self.m_min = m_min
        self.partner_count = partner_count
        self.lambda_reg = lambda_reg
        self.h_max = h_max
        self.rho_gate = rho_gate
        self.eta_acc = eta_acc
        self.seed = random_state

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cat_mask: np.ndarray | None = None,
    ) -> GraphCalResult:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 3:
            raise ValueError("Patch ridge requires at least three paired rows")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Patch ridge inputs must be finite")
        if not 0 < self.alpha_y <= 1 or not 0 < self.q_percentile < 100:
            raise ValueError("Invalid target weight or sparsity percentile")
        if self.kappa <= 0 or self.lambda_reg <= 0 or self.eta_cap <= 0 or self.eta_acc <= 0:
            raise ValueError("Invalid budget, ridge penalty, or distance cap")
        n, d = X.shape
        if cat_mask is None:
            cat_mask_arr = np.zeros(d, dtype=bool)
        else:
            cat_mask_arr = np.asarray(cat_mask, dtype=bool).reshape(-1)
            if cat_mask_arr.size != d:
                raise ValueError("cat_mask must mark every predictor column")
        num_mask = ~cat_mask_arr
        d_num = int(num_mask.sum())

        self.random_state = np.random.default_rng(self.seed)
        k = self.k or min(int(math.ceil(2.0 * math.sqrt(n))), 50)
        k = max(2, min(k, n - 1))

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        Xn = x_scaler.fit_transform(X)
        yn = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)
        z = np.concatenate([Xn, (self.alpha_y * yn).reshape(-1, 1)], axis=1)
        knn_dists, knn_idxs = _neighbor_tables(z, k)
        density = 1.0 / (np.mean(knn_dists, axis=1) + _EPS)
        tau = float(np.percentile(density, self.q_percentile, method="linear"))
        sparse_indices = np.flatnonzero(density < tau)

        diagnostics: dict[str, Any] = {
            "variant": VARIANT_ID,
            "k": int(k),
            "tau": tau,
            "joint_dimension": int(z.shape[1]),
            "d_num": d_num,
            "d_cat": int(cat_mask_arr.sum()),
            "num_sparse_nodes": int(sparse_indices.size),
            "num_generated": 0,
            "num_accepted": 0,
            "num_gated": 0,
            "num_small_patch": 0,
            "augmentation_ratio": 0.0,
        }
        self.x_scaler_ = x_scaler
        self.y_scaler_ = y_scaler
        self.reference_z_ = np.array(z, dtype=np.float64, copy=True)
        self.density_ = np.array(density, dtype=np.float64, copy=True)
        self.sparse_indices_ = np.array(sparse_indices, dtype=int, copy=True)
        self.k_ = int(k)
        self.cat_mask_ = cat_mask_arr.copy()

        if sparse_indices.size == 0 or d_num == 0:
            return GraphCalResult(X.copy(), y.copy(), diagnostics)

        adjacency, edge_weights = _symmetrized_adjacency(knn_idxs, knn_dists, z)
        n3 = min(_N3, n - 1)
        n3_dist, _ = _neighbor_tables(z, n3)
        x_num_all = Xn[:, num_mask]

        generated_X: list[np.ndarray] = []
        generated_y: list[float] = []
        num_generated = 0
        num_accepted = 0
        num_gated = 0
        num_small_patch = 0

        for i in sparse_indices[np.argsort(density[sparse_indices], kind="stable")]:
            rho_i = float(density[i])
            budget = int(math.ceil(self.kappa * max(0.0, (tau - rho_i) / max(tau, _EPS))))
            if budget <= 0:
                continue
            r_loc = float(np.median(n3_dist[i]))
            hop, path = _hop_and_path(int(i), adjacency, edge_weights, self.l_max)
            patch = _capped_patch(int(i), hop, path, r_loc, k, self.l_max, self.eta_cap)
            m_i = int(patch.size)
            if m_i < self.m_min:
                num_small_patch += 1
                continue

            x_patch = x_num_all[patch]
            y_patch = yn[patch]
            others = patch != i
            if not np.any(others):
                num_small_patch += 1
                continue
            num_dist = np.linalg.norm(x_patch[others] - x_num_all[i], axis=1)
            h_i = max(float(np.median(num_dist)), _EPS_H)
            phi_bar = _kernel_weights(x_patch, x_num_all[i], h_i)
            fit = _weighted_ridge(x_patch, y_patch, phi_bar, self.lambda_reg)
            leverage = np.asarray(fit["leverage"], dtype=np.float64)
            residual = np.asarray(fit["residual"], dtype=np.float64)
            guarded = np.minimum(leverage, self.h_max)
            loo = residual / np.maximum(1.0 - guarded, 1.0 - self.h_max)
            e_loo = float(np.sum(phi_bar * np.abs(loo)))
            y_med = _weighted_median(y_patch, phi_bar)
            s_mad = float(np.sum(phi_bar * np.abs(y_patch - y_med)))
            if not (s_mad > _EPS_S and e_loo <= self.rho_gate * s_mad):
                num_gated += 1
                continue

            partners_pool = patch[patch != i]
            s = min(self.partner_count, m_i - 1)
            if s < 1 or partners_pool.size < s:
                num_small_patch += 1
                continue

            accepted_here = 0
            max_attempts = _ATTEMPT_MULT * budget
            for attempt in range(1, max_attempts + 1):
                if accepted_here >= budget:
                    break
                partner_idx = self.random_state.choice(partners_pool, size=s, replace=False)
                partner_num = x_num_all[partner_idx]
                if s == 1:
                    v = np.ones(1, dtype=np.float64)
                else:
                    v = self.random_state.dirichlet(np.full(s, _ALPHA_DIR))
                if attempt % 2 == 0:
                    centroid = np.mean(partner_num, axis=0)
                    u = float(self.random_state.uniform(0.0, 1.0))
                    x_star_num = x_num_all[i] + 0.5 * u * (x_num_all[i] - centroid)
                else:
                    mix = v @ partner_num
                    x_star_num = 0.5 * x_num_all[i] + 0.5 * mix

                x_star = Xn[i].copy()
                x_star[num_mask] = x_star_num
                x_star[cat_mask_arr] = Xn[i, cat_mask_arr]

                prox = _kernel_weights(x_patch, x_star_num, h_i)
                centered = residual - float(prox @ residual)
                j_star = int(self.random_state.choice(m_i, p=prox))
                y_star = _predict_ridge(x_star_num, fit) + float(centered[j_star])
                z_star = np.concatenate([x_star, [self.alpha_y * y_star]])
                num_generated += 1
                if float(np.linalg.norm(z_star - z[i])) > self.eta_acc * r_loc:
                    continue
                x_back = x_scaler.inverse_transform(x_star.reshape(1, -1)).reshape(-1)
                y_back = float(y_scaler.inverse_transform(np.array([[y_star]]))[0, 0])
                generated_X.append(x_back)
                generated_y.append(y_back)
                accepted_here += 1
                num_accepted += 1

        if generated_X:
            X_aug = np.vstack([X, np.asarray(generated_X, dtype=np.float64)])
            y_aug = np.concatenate([y, np.asarray(generated_y, dtype=np.float64)])
        else:
            X_aug = X.copy()
            y_aug = y.copy()
        diagnostics.update({
            "num_generated": int(num_generated),
            "num_accepted": int(num_accepted),
            "num_gated": int(num_gated),
            "num_small_patch": int(num_small_patch),
            "augmentation_ratio": float((len(y_aug) - len(y)) / max(len(y), 1)),
        })
        return GraphCalResult(X_aug, y_aug, diagnostics)
