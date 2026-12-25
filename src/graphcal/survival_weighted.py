"""Revision 2: unscreened GraphCal proposals with empirical survival weights.

Keeps the current joint graph, sparsity budgets, hop neighborhoods, and
Ledoit-Wolf Gaussian. Drops both hard screens, sets the proposal count
per sparse anchor to b_i, and skips farthest-point retention. Each draw
receives a parameter-free reliability r_m in [0, 1] from geometric and
target survival ranks inside the source hop. Training keeps the base
MLP real mini-batch schedule and importance-samples a decoupled
synthetic batch.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from .augmenter import (
    GraphCalAugmenter,
    _neighbor_tables,
    scaled_identity_ledoit_wolf,
)
from .revision_models import FittedMLP, Network

VARIANT_ID = "graphcal_survival"
EPS_S = 1e-8
MAX_EPOCHS = 200
PATIENCE = 20
LEARNING_RATES = (1e-3, 3e-3)
WEIGHT_DECAY = 1e-4


@dataclass
class SurvivalGenerateResult:
    """Synthetic pool consumed by the Revision 2 fitter and protocol."""

    X_syn: np.ndarray
    y_syn: np.ndarray
    r: np.ndarray
    anchors: np.ndarray
    diagnostics: dict[str, Any]
    budgets: np.ndarray


def _numerical_mask(d: int, cat_mask: np.ndarray | None) -> np.ndarray:
    """True on numerical columns. None means every column is numerical."""
    if cat_mask is None:
        return np.ones(d, dtype=bool)
    mask = np.asarray(cat_mask, dtype=bool).reshape(-1)
    if mask.size != d:
        raise ValueError("cat_mask must have one entry per predictor column")
    return ~mask


def _project_num(X: np.ndarray, num_mask: np.ndarray) -> np.ndarray:
    """pi_num: numerical columns when d_num >= 1, otherwise the full vector."""
    if int(num_mask.sum()) >= 1:
        return np.asarray(X, dtype=np.float64)[:, num_mask]
    return np.asarray(X, dtype=np.float64)


def _kernel_weights(query: np.ndarray, refs: np.ndarray, bandwidth: float) -> np.ndarray:
    delta = refs - query.reshape(1, -1)
    sq = np.einsum("ij,ij->i", delta, delta)
    raw = np.exp(-sq / (2.0 * bandwidth * bandwidth))
    total = float(raw.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(refs.shape[0], 1.0 / max(refs.shape[0], 1), dtype=np.float64)
    return raw / total


def hop_numerical_bandwidth(feat: np.ndarray, hop_idx: np.ndarray, anchor: int) -> float:
    """Median numerical spacing from the source anchor, floored at EPS_S."""
    others = hop_idx[hop_idx != int(anchor)]
    if others.size == 0:
        return EPS_S
    dist = np.linalg.norm(feat[others] - feat[int(anchor)], axis=1)
    return float(max(float(np.median(dist)), EPS_S))


def hop_leave_self_nn_distances(z_hop: np.ndarray) -> np.ndarray:
    """Leave-self-out nearest-neighbor distance of every hop row."""
    z_hop = np.asarray(z_hop, dtype=np.float64)
    n_hop = int(z_hop.shape[0])
    if n_hop <= 1:
        return np.zeros(n_hop, dtype=np.float64)
    sq = np.einsum("ij,ij->i", z_hop, z_hop)
    dist_sq = sq[:, None] + sq[None, :] - 2.0 * z_hop @ z_hop.T
    np.fill_diagonal(dist_sq, np.inf)
    return np.sqrt(np.maximum(dist_sq.min(axis=1), 0.0))


def proposal_isolation(z_star: np.ndarray, z_hop: np.ndarray) -> float:
    """Nearest-neighbor distance from a proposal to the hop neighborhood."""
    delta = np.asarray(z_hop, dtype=np.float64) - np.asarray(z_star, dtype=np.float64).reshape(1, -1)
    return float(np.sqrt(np.maximum(np.einsum("ij,ij->i", delta, delta).min(), 0.0)))


def geometric_survival(d_hop: np.ndarray, d_proposal: float) -> float:
    """Fraction of real hop rows at least as isolated as the proposal."""
    d_hop = np.asarray(d_hop, dtype=np.float64).reshape(-1)
    if d_hop.size == 0:
        return 0.0
    return float(np.mean(d_hop >= float(d_proposal)))


def kernel_prediction(
    query_feat: np.ndarray,
    feat_hop: np.ndarray,
    y_hop: np.ndarray,
    bandwidth: float,
) -> float:
    weights = _kernel_weights(query_feat, feat_hop, bandwidth)
    return float(np.dot(weights, y_hop))


def leave_one_out_kernel_errors(
    feat_hop: np.ndarray,
    y_hop: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    """Absolute leave-one-out Nadaraya-Watson errors on real hop rows."""
    n_hop = int(feat_hop.shape[0])
    errors = np.zeros(n_hop, dtype=np.float64)
    for j in range(n_hop):
        others = np.arange(n_hop) != j
        if not np.any(others):
            errors[j] = 0.0
            continue
        y_hat = kernel_prediction(feat_hop[j], feat_hop[others], y_hop[others], bandwidth)
        errors[j] = abs(float(y_hop[j]) - y_hat)
    return errors


def target_survival(loo_errors: np.ndarray, proposal_error: float) -> float:
    """Fraction of real hop rows whose LOO error is at least the proposal error."""
    loo_errors = np.asarray(loo_errors, dtype=np.float64).reshape(-1)
    if loo_errors.size == 0:
        return 0.0
    return float(np.mean(loo_errors >= float(proposal_error)))


def survival_weight(
    z_hop: np.ndarray,
    feat_hop: np.ndarray,
    y_hop: np.ndarray,
    z_star: np.ndarray,
    feat_star: np.ndarray,
    y_star: float,
    bandwidth: float,
    d_hop: np.ndarray | None = None,
    loo_errors: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (p_geo, p_tar, r) for one proposal against its source hop."""
    if d_hop is None:
        d_hop = hop_leave_self_nn_distances(z_hop)
    if loo_errors is None:
        loo_errors = leave_one_out_kernel_errors(feat_hop, y_hop, bandwidth)
    p_geo = geometric_survival(d_hop, proposal_isolation(z_star, z_hop))
    y_loc = kernel_prediction(feat_star, feat_hop, y_hop, bandwidth)
    p_tar = target_survival(loo_errors, abs(float(y_star) - y_loc))
    r_m = float(min(max(p_geo * p_tar, 0.0), 1.0))
    return p_geo, p_tar, r_m


class SurvivalWeightedGenerator(GraphCalAugmenter):
    """Unscreened GraphCal generator that emits survival-weighted proposals.

    Hop neighborhoods always contain the source anchor, so a constructed
    GraphCal hop is never empty. If a hop were empty, that anchor would
    emit zero rows because the local Gaussian and kernel objects would be
    undefined.
    """

    def __init__(
        self,
        k: int | None = None,
        q_percentile: float = 30.0,
        hop_count: int = 2,
        kappa: float = 2.0,
        alpha_y: float = 1.0,
        min_multiplier: float = 2.0,
        max_hops: int = 4,
        covariance: str = "ledoit_wolf",
        adaptive_budget: bool = True,
        graph_space: str = "joint",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            k=k,
            q_percentile=q_percentile,
            hop_count=hop_count,
            kappa=kappa,
            gamma=1.0,
            alpha_y=alpha_y,
            min_multiplier=min_multiplier,
            max_hops=max_hops,
            covariance=covariance,
            verify=False,
            adaptive_budget=adaptive_budget,
            graph_space=graph_space,
            residual_screen=False,
            ridge_residual=False,
            random_state=random_state,
        )
        self.gamma = 1.0
        self.verify = False
        self.residual_screen = False

    def generate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cat_mask: np.ndarray | None = None,
    ) -> SurvivalGenerateResult:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 3:
            raise ValueError("GraphCal requires at least three paired rows")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("GraphCal inputs must be finite")
        if not 0 < self.alpha_y <= 1 or not 0 < self.q_percentile < 100:
            raise ValueError("Invalid target weight or sparsity percentile")
        if not 1 <= self.hop_count <= self.max_hops:
            raise ValueError("Hop count must lie between one and max_hops")
        if self.graph_space not in {"joint", "features", "target"}:
            raise ValueError("Unknown graph space")

        self.random_state = np.random.default_rng(self.seed)
        n, d = X.shape
        k = self.k or min(int(math.ceil(2.0 * math.sqrt(n))), 50)
        k = max(2, min(k, n - 1))

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        Xn = x_scaler.fit_transform(X)
        yn = y_scaler.fit_transform(y.reshape(-1, 1)).reshape(-1)
        z = np.concatenate([Xn, (self.alpha_y * yn).reshape(-1, 1)], axis=1)
        p = int(z.shape[1])
        required = 2 * p
        if self.graph_space == "joint":
            graph_z = z
        elif self.graph_space == "features":
            graph_z = Xn
        else:
            graph_z = yn[:, None]
        knn_dists, knn_idxs = _neighbor_tables(graph_z, k)

        density = 1.0 / (np.mean(knn_dists, axis=1) + 1e-12)
        tau = float(np.percentile(density, self.q_percentile, method="linear"))
        sparse_indices = np.flatnonzero(density < tau)

        if self.graph_space == "joint":
            real_graph_dist = np.mean(knn_dists, axis=1)
        else:
            real_graph_dist = np.mean(_neighbor_tables(z, k)[0], axis=1)
        real_graph_med = float(np.median(real_graph_dist))
        self.train_mean_dist_ = np.asarray(real_graph_dist, dtype=np.float64)
        self._set_fitted_state(
            x_scaler, y_scaler, z, density, sparse_indices, k, self.delta * real_graph_med,
        )

        num_mask = _numerical_mask(d, cat_mask)
        feat = _project_num(Xn, num_mask)
        budgets = np.zeros(n, dtype=int)
        diagnostics: dict[str, Any] = {
            "k": int(k),
            "tau": tau,
            "joint_dimension": p,
            "required_neighborhood": int(required),
            "max_hops": int(self.max_hops),
            "num_sparse_nodes": int(sparse_indices.size),
            "num_generated": 0,
            "num_accepted": 0,
            "anchors_below_2p": 0,
            "max_hops_used": 0,
            "augmentation_ratio": 0.0,
            "covariance": self.covariance,
            "gamma": float(self.gamma),
            "kappa": float(self.kappa),
            "screens": False,
            "farthest_point": False,
            "d_num": int(num_mask.sum()) if cat_mask is not None else int(d),
            "mean_r": 0.0,
            "R_syn": 0.0,
            "n_syn": 0,
            "sum_budget": 0,
            "empty_hop_anchors": 0,
            "variant": VARIANT_ID,
        }

        empty_X = np.empty((0, d), dtype=np.float64)
        empty_y = np.empty((0,), dtype=np.float64)
        empty_r = np.empty((0,), dtype=np.float64)
        empty_a = np.empty((0,), dtype=int)
        if sparse_indices.size == 0:
            return SurvivalGenerateResult(
                empty_X, empty_y, empty_r, empty_a, diagnostics, budgets,
            )

        adjacency: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            for j in knn_idxs[i]:
                j_int = int(j)
                adjacency[i].add(j_int)
                adjacency[j_int].add(i)

        generated_X: list[np.ndarray] = []
        generated_y: list[float] = []
        generated_r: list[float] = []
        generated_a: list[int] = []
        below_2p = 0
        max_hops_used = 0
        empty_hop_anchors = 0
        num_generated = 0

        for i in sparse_indices[np.argsort(density[sparse_indices], kind="stable")]:
            rho_i = density[i]
            budget = int(math.ceil(self.kappa * max(0.0, (tau - rho_i) / max(tau, 1e-12))))
            if not self.adaptive_budget:
                budget = int(math.ceil(self.kappa))
            budgets[int(i)] = max(budget, 0)
            if budget <= 0:
                continue

            hop = self.hop_count
            neighborhood = self._l_hop_neighbors(int(i), adjacency, hop)
            while len(neighborhood) < required and hop < self.max_hops:
                hop += 1
                neighborhood = self._l_hop_neighbors(int(i), adjacency, hop)
            max_hops_used = max(max_hops_used, hop)
            if len(neighborhood) < required:
                below_2p += 1
            if not neighborhood:
                empty_hop_anchors += 1
                continue

            neigh_idx = np.array(sorted(neighborhood), dtype=int)
            z_local = z[neigh_idx]
            mu = np.mean(z_local, axis=0)
            if self.covariance == "ledoit_wolf":
                cov = scaled_identity_ledoit_wolf(z_local)
            elif self.covariance == "empirical":
                cov = (
                    np.cov(z_local, rowvar=False, ddof=0)
                    if z_local.shape[0] > 1
                    else np.zeros((p, p))
                )
            elif self.covariance == "diagonal":
                cov = np.diag(np.var(z_local, axis=0))
            else:
                raise ValueError("Unknown covariance estimator")

            samples = self._draw_gaussian(mu, cov, budget)
            num_generated += int(samples.shape[0])
            bandwidth = hop_numerical_bandwidth(feat, neigh_idx, int(i))
            feat_hop = feat[neigh_idx]
            y_hop = yn[neigh_idx]
            d_hop = hop_leave_self_nn_distances(z_local)
            loo_errors = leave_one_out_kernel_errors(feat_hop, y_hop, bandwidth)

            x_std = samples[:, :-1]
            y_std = samples[:, -1] / max(self.alpha_y, 1e-12)
            x_back = x_scaler.inverse_transform(x_std)
            y_back = y_scaler.inverse_transform(y_std.reshape(-1, 1)).reshape(-1)
            query_feat = _project_num(x_std, num_mask)

            for m in range(samples.shape[0]):
                _, _, r_m = survival_weight(
                    z_local,
                    feat_hop,
                    y_hop,
                    samples[m],
                    query_feat[m],
                    float(y_std[m]),
                    bandwidth,
                    d_hop=d_hop,
                    loo_errors=loo_errors,
                )
                generated_X.append(np.asarray(x_back[m], dtype=np.float64))
                generated_y.append(float(y_back[m]))
                generated_r.append(r_m)
                generated_a.append(int(i))

        if generated_X:
            X_syn = np.vstack(generated_X)
            y_syn = np.asarray(generated_y, dtype=np.float64)
            r = np.asarray(generated_r, dtype=np.float64)
            anchors = np.asarray(generated_a, dtype=int)
        else:
            X_syn, y_syn, r, anchors = empty_X, empty_y, empty_r, empty_a

        n_syn = int(y_syn.size)
        mean_r = float(np.mean(r)) if n_syn else 0.0
        diagnostics.update({
            "num_generated": int(num_generated),
            "num_accepted": n_syn,
            "anchors_below_2p": int(below_2p),
            "max_hops_used": int(max_hops_used),
            "augmentation_ratio": float(n_syn / max(n, 1)),
            "mean_r": mean_r,
            "R_syn": float(np.sum(r)) if n_syn else 0.0,
            "n_syn": n_syn,
            "sum_budget": int(budgets.sum()),
            "empty_hop_anchors": int(empty_hop_anchors),
        })
        return SurvivalGenerateResult(X_syn, y_syn, r, anchors, diagnostics, budgets)


def generate_survival_weighted(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cat_mask: np.ndarray | None = None,
    random_state: int = 42,
    k: int | None = None,
) -> SurvivalGenerateResult:
    generator = SurvivalWeightedGenerator(k=k, random_state=random_state)
    return generator.generate(X, y, cat_mask=cat_mask)


def fit_mlp_survival(
    x,
    y,
    x_tune,
    y_tune,
    *,
    seed,
    x_syn=None,
    y_syn=None,
    r=None,
    configuration=0,
    learning_rate=None,
    max_epochs=MAX_EPOCHS,
):
    """Train the shared MLP with survival-weighted MAE and decoupled batches."""
    if configuration not in (0, 1):
        raise ValueError("Only the two paired configurations are defined")
    if learning_rate is None:
        learning_rate = LEARNING_RATES[configuration]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    x_tune = np.asarray(x_tune, dtype=np.float64)
    y_tune = np.asarray(y_tune, dtype=np.float64).reshape(-1)
    if x_syn is None or y_syn is None or (np.asarray(y_syn).size == 0):
        x_syn_arr = np.empty((0, x.shape[1]), dtype=np.float64)
        y_syn_arr = np.empty((0,), dtype=np.float64)
        r_arr = np.empty((0,), dtype=np.float64)
    else:
        x_syn_arr = np.asarray(x_syn, dtype=np.float64)
        y_syn_arr = np.asarray(y_syn, dtype=np.float64).reshape(-1)
        if r is None:
            raise ValueError("Survival weights are required when synthetic rows are present")
        r_arr = np.asarray(r, dtype=np.float64).reshape(-1)
        if x_syn_arr.shape[0] != y_syn_arr.size or r_arr.size != y_syn_arr.size:
            raise ValueError("Synthetic features, targets, and weights must share a row count")
        if np.any(r_arr < 0.0) or np.any(r_arr > 1.0) or not np.isfinite(r_arr).all():
            raise ValueError("Survival weights must lie in [0, 1]")

    torch.manual_seed(seed)
    scaler = StandardScaler().fit(x)
    tx = torch.tensor(scaler.transform(x), dtype=torch.float32)
    tt = torch.tensor(scaler.transform(x_tune), dtype=torch.float32)
    ym = float(np.mean(y))
    ys = max(float(np.std(y)), 1e-8)
    ty = torch.tensor((y - ym) / ys, dtype=torch.float32)
    n_syn = int(y_syn_arr.size)
    if n_syn:
        tx_syn = torch.tensor(scaler.transform(x_syn_arr), dtype=torch.float32)
        ty_syn = torch.tensor((y_syn_arr - ym) / ys, dtype=torch.float32)
        r_np = np.asarray(r_arr, dtype=np.float64)
    else:
        tx_syn = torch.empty((0, x.shape[1]), dtype=torch.float32)
        ty_syn = torch.empty((0,), dtype=torch.float32)
        r_np = np.empty((0,), dtype=np.float64)

    n_real = int(ty.numel())
    R_syn = float(np.sum(r_np)) if n_syn else 0.0
    if R_syn > 0.0:
        q = r_np / R_syn
        q = np.where(r_np > 0.0, q, 0.0)
        q_sum = float(q.sum())
        if q_sum <= 0.0 or not np.isfinite(q_sum):
            R_syn = 0.0
            q = np.empty((0,), dtype=np.float64)
        else:
            q = q / q_sum
    else:
        q = np.empty((0,), dtype=np.float64)

    targets = torch.linspace(float(ty.min()), float(ty.max()), 22)[1:-1]
    net = Network(x.shape[1], targets)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed + 7919)
    syn_rng = np.random.default_rng(seed + 104729)
    best_loss = float("inf")
    best = None
    stale = 0
    history = []
    for epoch in range(max_epochs):
        net.train()
        total = 0.0
        n_updates = 0
        for indices in torch.randperm(n_real, generator=generator).split(128):
            xb, yb = tx[indices], ty[indices]
            pred, _ = net(xb)
            real_term = F.l1_loss(pred, yb)
            if R_syn > 0.0:
                b_syn = min(int(indices.numel()), n_syn)
                syn_idx = syn_rng.choice(n_syn, size=b_syn, replace=True, p=q)
                if np.any(r_np[syn_idx] <= 0.0):
                    raise RuntimeError("Zero-weight synthetic draws must not enter a batch")
                pred_syn, _ = net(tx_syn[syn_idx])
                syn_term = torch.abs(pred_syn - ty_syn[syn_idx]).mean()
                loss = (n_real / (n_real + R_syn)) * real_term + (R_syn / (n_real + R_syn)) * syn_term
            else:
                loss = real_term
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
            n_updates += 1
        expected_updates = int(math.ceil(n_real / 128))
        if n_updates != expected_updates:
            raise RuntimeError("Real epoch length must match the base MLP mini-batch schedule")
        net.eval()
        with torch.no_grad():
            tune_prediction = net(tt)[0].numpy() * ys + ym
        tune_loss = float(np.mean(np.abs(tune_prediction - y_tune)))
        history.append({"epoch": epoch + 1, "training_loss": total / n_real, "tuning_mae": tune_loss})
        if tune_loss < best_loss:
            best_loss = tune_loss
            best = copy.deepcopy(net.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    net.load_state_dict(best)
    return FittedMLP(net, scaler, ym, ys, history)
