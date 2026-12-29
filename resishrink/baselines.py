"""Post-hoc residual-correction baselines on the same frozen network."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .correction import MethodError, direct_distances, knn_indices, require_finite

CS_K = 10
CS_A = 0.8
CS_STEPS = 50
CS_SYMMETRIZE = "max"


def quinlan_predict(xf_scaled, yf, pf, xq_scaled, pq, k, leave_self=False):
    dist = direct_distances(xq_scaled, xf_scaled)
    idx = knn_indices(dist, k, leave_self=leave_self)
    rows = np.arange(len(xq_scaled))[:, None]
    d_k = dist[rows, idx]
    weights = 1.0 / (d_k + 0.5)
    composite = np.asarray(yf, dtype=np.float64)[idx] + pq[:, None] - np.asarray(pf, dtype=np.float64)[idx]
    wsum = weights.sum(axis=1)
    if np.any(wsum <= 0):
        raise MethodError("quinlan weights vanished")
    return (weights * composite).sum(axis=1) / wsum


def resmem_sigma_base(zf: np.ndarray) -> float:
    dist = direct_distances(zf, zf)
    np.fill_diagonal(dist, np.inf)
    rank = min(50, zf.shape[0] - 1)
    if rank < 1:
        raise MethodError("resmem needs at least two fitting rows")
    kth = np.partition(dist, rank - 1, axis=1)[:, rank - 1]
    sigma = float(np.median(kth))
    if not np.isfinite(sigma) or sigma <= 0:
        raise MethodError("resmem median neighbour distance is not positive")
    return sigma


def resmem_residual(zf, residual, zq, k, sigma, leave_self=False):
    dist = direct_distances(zq, zf)
    idx = knn_indices(dist, k, leave_self=leave_self)
    rows = np.arange(len(zq))[:, None]
    d_k = dist[rows, idx]
    # Same kernel exp(-dist/sigma); subtract the row minimum so exp() cannot underflow to all zeros.
    shifted = d_k - np.min(d_k, axis=1, keepdims=True)
    weights = np.exp(-shifted / sigma)
    wsum = weights.sum(axis=1, keepdims=True)
    if np.any(wsum <= 0):
        raise MethodError("resmem weights vanished")
    weights = weights / wsum
    values = np.asarray(residual, dtype=np.float64)[idx]
    return (weights * values).sum(axis=1)


def gp_kernel(n_features: int, ard: bool):
    length = np.full(n_features, math.sqrt(n_features)) if ard else math.sqrt(n_features)
    return ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=length, length_scale_bounds=(1e-2, 1e3), nu=1.5
    ) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-8, 1e2))


def fit_gp(x, y, ard: bool, seed: int) -> GaussianProcessRegressor:
    gp = GaussianProcessRegressor(
        kernel=gp_kernel(x.shape[1], ard),
        normalize_y=True,
        n_restarts_optimizer=1,
        random_state=seed,
        copy_X_train=True,
    )
    gp.fit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return gp


def gbm_residual_predict(xf, residual, xt, yt, ft, xq, fq, max_leaf_nodes: int, seed: int):
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=500,
        min_samples_leaf=10,
        max_leaf_nodes=max_leaf_nodes,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(np.asarray(xf, dtype=np.float64), np.asarray(residual, dtype=np.float64))
    best_mae, best_iter, stale = float("inf"), None, 0
    staged_tune = list(model.staged_predict(np.asarray(xt, dtype=np.float64)))
    if len(staged_tune) != 500:
        raise MethodError(f"gbm_resid staged {len(staged_tune)} iterations, expected 500")
    for i, r_tune in enumerate(staged_tune, start=1):
        mae = float(np.mean(np.abs((ft + r_tune) - yt)))
        if mae < best_mae:
            best_mae, best_iter, stale = mae, i, 0
        else:
            stale += 1
            if stale >= 50:
                break
    if best_iter is None:
        raise MethodError("gbm_resid failed to select an iteration")
    r_query = None
    for i, r_q in enumerate(model.staged_predict(np.asarray(xq, dtype=np.float64)), start=1):
        if i == best_iter:
            r_query = r_q
            break
    if r_query is None:
        raise MethodError("gbm_resid missing staged query prediction")
    return require_finite("gbm_resid", fq + r_query), best_iter, best_mae


def _symmetrize_knn(features: np.ndarray, k: int) -> np.ndarray:
    n = features.shape[0]
    k_eff = min(k, n - 1)
    dist = direct_distances(features, features)
    np.fill_diagonal(dist, np.inf)
    idx = knn_indices(dist, k_eff, leave_self=False)
    adj = np.zeros((n, n), dtype=np.float64)
    rows = np.repeat(np.arange(n), k_eff)
    adj[rows, idx.reshape(-1)] = 1.0
    if CS_SYMMETRIZE == "max":
        adj = np.maximum(adj, adj.T)
    elif CS_SYMMETRIZE == "sum":
        adj = adj + adj.T
        adj = np.minimum(adj, 1.0)
    else:
        raise MethodError(f"unknown C&S symmetrize rule {CS_SYMMETRIZE}")
    np.fill_diagonal(adj, 0.0)
    return adj


def cs_correct_predict(xf_scaled, residual, xq_scaled, fq, scale: float):
    x_all = np.vstack([xf_scaled, xq_scaled])
    adj = _symmetrize_knn(x_all, CS_K)
    deg = adj.sum(axis=1)
    inv_sqrt = np.zeros_like(deg)
    positive = deg > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(deg[positive])
    s_mat = (inv_sqrt[:, None] * adj) * inv_sqrt[None, :]
    e0 = np.zeros(x_all.shape[0], dtype=np.float64)
    e0[: len(residual)] = np.asarray(residual, dtype=np.float64)
    e = e0.copy()
    for _ in range(CS_STEPS):
        e = (1.0 - CS_A) * e0 + CS_A * (s_mat @ e)
    pred = np.asarray(fq, dtype=np.float64) + scale * e[len(residual) :]
    return require_finite("cs_correct", pred)


def select_by_tuning(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise MethodError("no candidate settings")
    best = candidates[0]
    for cand in candidates[1:]:
        if cand["tuning_mae"] < best["tuning_mae"]:
            best = cand
    return best

