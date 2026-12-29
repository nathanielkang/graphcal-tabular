"""Sparse and dense evaluation regions in joint feature-target space."""
from __future__ import annotations

import math

import numpy as np
from sklearn.preprocessing import StandardScaler

SPARSE_PERCENTILE = 30.0


def voronoi_indices(query: np.ndarray, reference: np.ndarray, block: int = 4096) -> np.ndarray:
    """Nearest reference row for each query.

    Equal Euclidean distances resolve to the smallest reference index.
    Squared distances are compared in reference order, and a later block
    replaces an earlier one only when it is strictly closer.
    """
    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if query.ndim == 1:
        query = query.reshape(1, -1)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("Voronoi queries and references must share a coordinate dimension")
    if reference.shape[0] < 1 or query.shape[0] < 1:
        raise ValueError("Voronoi assignment needs at least one query and one reference row")
    best_sq = np.full(query.shape[0], np.inf)
    best_ix = np.zeros(query.shape[0], dtype=int)
    q_sq = np.einsum("ij,ij->i", query, query)
    r_sq = np.einsum("ij,ij->i", reference, reference)
    for start in range(0, reference.shape[0], block):
        stop = min(start + block, reference.shape[0])
        dist_sq = q_sq[:, None] + r_sq[start:stop][None, :] - 2.0 * query @ reference[start:stop].T
        local = np.argmin(dist_sq, axis=1)
        local_sq = dist_sq[np.arange(query.shape[0]), local]
        better = local_sq < best_sq
        best_sq[better] = local_sq[better]
        best_ix[better] = local[better] + start
    return best_ix


def _neighbor_tables(points: np.ndarray, k: int, block: int = 512):
    """k nearest other rows. Exact distance ties keep the smallest index."""
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if k < 1 or k > n - 1:
        raise ValueError("Neighborhood size must exclude self and stay inside the sample")
    nn_idx = np.empty((n, k), dtype=int)
    nn_dist = np.empty((n, k), dtype=np.float64)
    sq = np.einsum("ij,ij->i", points, points)
    for start in range(0, n, block):
        stop = min(start + block, n)
        block_x = points[start:stop]
        dist_sq = sq[start:stop, None] + sq[None, :] - 2.0 * block_x @ points.T
        rows = np.arange(stop - start)
        dist_sq[rows, rows + start] = np.inf
        kth = np.partition(dist_sq, k - 1, axis=1)[:, k - 1]
        for i in range(stop - start):
            row = dist_sq[i]
            closer = np.flatnonzero(row < kth[i])
            tied = np.flatnonzero(row == kth[i])
            tied.sort()
            need = k - closer.size
            if need < 0 or tied.size < need:
                raise RuntimeError("k-nearest tie resolution could not fill the neighborhood")
            chosen = np.concatenate((closer, tied[:need]))
            chosen = chosen[np.lexsort((chosen, row[chosen]))]
            nn_idx[start + i] = chosen
            nn_dist[start + i] = np.sqrt(np.maximum(row[chosen], 0.0))
    return nn_dist, nn_idx


def sparse_regions(xf, yf, xe, ye):
    """Mark low-density rows. Used only for scoring, never for prediction.

    Density is the inverse mean distance to the k nearest fitting rows in the
    standardized (features, target) space. Fitting rows below the 30th
    percentile are sparse; a test row inherits the label of its nearest
    fitting row. Returns (test mask, number of sparse fitting rows).
    """
    xf = np.asarray(xf, dtype=np.float64)
    yf = np.asarray(yf, dtype=np.float64).reshape(-1)
    n = len(yf)
    k = max(2, min(min(int(math.ceil(2.0 * math.sqrt(n))), 50), n - 1))
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    z = np.concatenate([x_scaler.fit_transform(xf), y_scaler.fit_transform(yf.reshape(-1, 1))], axis=1)
    dists, _ = _neighbor_tables(z, k)
    density = 1.0 / (np.mean(dists, axis=1) + 1e-12)
    tau = float(np.percentile(density, SPARSE_PERCENTILE, method="linear"))
    sparse_fit = np.flatnonzero(density < tau)
    ze = np.column_stack((x_scaler.transform(np.asarray(xe, dtype=np.float64)),
                          y_scaler.transform(np.asarray(ye, dtype=np.float64).reshape(-1, 1)).reshape(-1)))
    return np.isin(voronoi_indices(ze, z), sparse_fit), int(len(sparse_fit))


def region_mae(y, pred, sparse):
    """Mean absolute error overall and inside each region."""
    err = np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))
    sparse = np.asarray(sparse, dtype=bool)
    if not sparse.any() or sparse.all():
        raise ValueError("empty sparse or dense test region")
    out = {"overall": float(err.mean()), "sparse": float(err[sparse].mean()), "dense": float(err[~sparse].mean())}
    if not all(np.isfinite(v) for v in out.values()):
        raise ValueError("non-finite evaluation error")
    return out
