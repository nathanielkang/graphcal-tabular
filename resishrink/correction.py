"""ResiShrink: calibrated residual correction for a frozen neural regressor.

The corrected prediction is f(x) + alpha * r_hat(x). Neighbors are found in a
gradient-weighted feature space, r_hat is a kernel-weighted median of their
fitting residuals, and alpha minimizes leave-one-out absolute error on [0, 1].
"""
from __future__ import annotations

import math

import numpy as np
import torch

EPS = 1e-8


class MethodError(RuntimeError):
    """Raised when a method cannot produce a finite prediction."""


def require_finite(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if out.size == 0 or not np.isfinite(out).all():
        raise MethodError(f"{name} produced non-finite or empty predictions")
    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Smallest value whose cumulative weight is at least half the total."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.shape != w.shape:
        raise MethodError("weighted_median shape mismatch")
    if v.ndim == 1:
        v = v[None, :]
        w = w[None, :]
        squeeze = True
    elif v.ndim == 2:
        squeeze = False
    else:
        raise MethodError("weighted_median expects 1d or 2d arrays")
    if np.any(w < 0) or not np.isfinite(v).all() or not np.isfinite(w).all():
        raise MethodError("weighted_median received invalid values or weights")
    total = w.sum(axis=-1, keepdims=True)
    if np.any(total <= 0):
        raise MethodError("weighted_median needs positive total weight")
    order = np.argsort(v, axis=-1, kind="mergesort")
    v_s = np.take_along_axis(v, order, axis=-1)
    w_s = np.take_along_axis(w, order, axis=-1)
    cdf = np.cumsum(w_s, axis=-1)
    hit = cdf >= 0.5 * total
    idx = hit.argmax(axis=-1)
    out = np.take_along_axis(v_s, idx[:, None], axis=-1)[:, 0]
    return out[0] if squeeze else out


def exact_l1_alpha(residual: np.ndarray, estimate: np.ndarray) -> float:
    """Exact minimizer in [0, 1] of mean |r - alpha * r_hat|."""
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    q = np.asarray(estimate, dtype=np.float64).reshape(-1)
    if r.shape != q.shape:
        raise MethodError("alpha residual/estimate length mismatch")
    mask = np.abs(q) > 1e-12
    if not np.any(mask):
        return 0.0
    ratios = r[mask] / q[mask]
    weights = np.abs(q[mask])
    alpha = float(weighted_median(ratios, weights))
    return float(np.clip(alpha, 0.0, 1.0))


def brute_force_alpha(residual: np.ndarray, estimate: np.ndarray, grid: int = 2001) -> float:
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    q = np.asarray(estimate, dtype=np.float64).reshape(-1)
    alphas = np.linspace(0.0, 1.0, grid)
    losses = np.mean(np.abs(r[None, :] - alphas[:, None] * q[None, :]), axis=1)
    return float(alphas[int(np.argmin(losses))])


def direct_distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise MethodError("direct_distances needs matching 2d arrays")
    diff = q[:, None, :] - r[None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))


def knn_indices(distances: np.ndarray, k: int, leave_self: bool) -> np.ndarray:
    d = np.array(distances, dtype=np.float64, copy=True)
    n_query, n_ref = d.shape
    if leave_self:
        if n_query != n_ref:
            raise MethodError("leave-one-out distances must be square")
        np.fill_diagonal(d, np.inf)
        k_eff = min(k, n_ref - 1)
    else:
        k_eff = min(k, n_ref)
    if k_eff < 1:
        raise MethodError("kNN needs at least one reference neighbour")
    # Stable: distance, then index.
    order = np.lexsort((np.broadcast_to(np.arange(n_ref), d.shape), d), axis=1)
    return order[:, :k_eff]


def num_neighbors(n_fit: int) -> int:
    """Number of neighbors: ceil(2 sqrt n), capped at 50 and at n - 1."""
    return int(min(math.ceil(2.0 * math.sqrt(n_fit)), 50, n_fit - 1))


def local_neighbor_weights(ref_x, ref_r, query_x, k, leave_self=False):
    """Neighbors, distances, bandwidth and Gaussian weights for each query.

    The bandwidth h is the smallest positive neighbor distance (1 if none).
    """
    dist = direct_distances(query_x, ref_x)
    idx = knn_indices(dist, k, leave_self=leave_self)
    rows = np.arange(len(query_x))[:, None]
    d_k = dist[rows, idx]
    positive = np.where(d_k > EPS, d_k, np.inf)
    h = np.min(positive, axis=1)
    h = np.where(np.isfinite(h), h, 1.0)
    weights = np.exp(-(d_k ** 2) / (2.0 * h[:, None] ** 2))
    values = np.asarray(ref_r, dtype=np.float64)[idx]
    return values, weights, idx, d_k, h


def local_weighted_median(ref_x, ref_r, query_x, k, leave_self=False):
    """Kernel-weighted median of the k nearest residuals.

    The bandwidth h is the smallest positive neighbor distance (1 if none).
    """
    values, weights, idx, d_k, h = local_neighbor_weights(
        ref_x, ref_r, query_x, k, leave_self=leave_self,
    )
    return weighted_median(values, weights), idx, d_k, h


def local_weighted_mean(ref_x, ref_r, query_x, k, leave_self=False):
    """Kernel-weighted mean of the k nearest residuals, with the same neighbors and weights."""
    values, weights, idx, d_k, h = local_neighbor_weights(
        ref_x, ref_r, query_x, k, leave_self=leave_self,
    )
    total = weights.sum(axis=-1)
    if np.any(total <= 0) or not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise MethodError("local_weighted_mean received invalid values or weights")
    return (values * weights).sum(axis=-1) / total, idx, d_k, h


def mlp_predict_and_hidden(model, x: np.ndarray):
    """Return predictions in target units, penultimate embeddings and standardized inputs."""
    model.network.eval()
    scaled = model.scaler.transform(np.asarray(x, dtype=np.float64))
    preds, hidden = [], []
    with torch.no_grad():
        tx = torch.as_tensor(scaled, dtype=torch.float32)
        for chunk in tx.split(2048):
            p, z = model.network(chunk)
            preds.append(p.numpy())
            hidden.append(z.numpy())
    pred = np.concatenate(preds) * model.y_scale + model.y_mean
    z = np.concatenate(hidden).astype(np.float64)
    return require_finite("mlp", pred), z, np.asarray(scaled, dtype=np.float64)


def sensitivity_g(model, x_scaled: np.ndarray) -> np.ndarray:
    """Mean absolute input gradient per feature, normalized to mean 1."""
    model.network.eval()
    tx = torch.tensor(np.asarray(x_scaled, dtype=np.float32), requires_grad=True)
    pred, _ = model.network(tx)
    grad = torch.autograd.grad(pred.sum(), tx)[0].detach().cpu().numpy().astype(np.float64)
    g = np.mean(np.abs(grad), axis=0)
    return g / max(float(g.mean()), EPS)


def resishrink_correct(model, xf, yf, xq, *, euclid: bool = False, estimator: str = "median",
                       alpha_fixed: float | None = None):
    """Correct predictions for xq using fitting rows (xf, yf).

    euclid=True replaces the gradient weights with ones (ablation).
    estimator='mean' replaces the weighted median with the weighted mean on the
    same neighbors and weights, then refits alpha by the same L1 rule.
    alpha_fixed=1 applies the neighbor estimate in full.
    Returns the corrected predictions and a dict with alpha, k and g.
    """
    if estimator not in ("median", "mean"):
        raise MethodError(f"unknown residual estimator {estimator}")
    pf, _, xs_f = mlp_predict_and_hidden(model, xf)
    pq, _, xs_q = mlp_predict_and_hidden(model, xq)
    residual = np.asarray(yf, dtype=np.float64) - pf
    g = np.ones(xs_f.shape[1], dtype=np.float64) if euclid else sensitivity_g(model, xs_f)
    uf, uq = xs_f * g, xs_q * g
    k = num_neighbors(len(xf))
    local = local_weighted_mean if estimator == "mean" else local_weighted_median
    if alpha_fixed is None:
        loo, _, _, _ = local(uf, residual, uf, k, leave_self=True)
        alpha = exact_l1_alpha(residual, loo)
    else:
        alpha = float(alpha_fixed)
        if not np.isfinite(alpha):
            raise MethodError("alpha_fixed is non-finite")
    r_hat, _, _, _ = local(uf, residual, uq, k, leave_self=False)
    pred = pq + alpha * r_hat
    return require_finite("resishrink", pred), {"alpha": alpha, "k": k, "g": g.tolist()}

