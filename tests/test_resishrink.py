"""Unit tests. Run with: python tests/test_resishrink.py"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resishrink.baselines import cs_correct_predict, quinlan_predict  # noqa: E402
from resishrink.correction import (  # noqa: E402
    brute_force_alpha, direct_distances, exact_l1_alpha, knn_indices, local_neighbor_weights,
    local_weighted_mean, local_weighted_median, mlp_predict_and_hidden, resishrink_correct,
    num_neighbors, sensitivity_g, weighted_median,
)
from run_experiments import CONTROLS as RUN_CONTROLS, expand_methods  # noqa: E402
from score_results import CONTROLS as SCORE_CONTROLS, GROUPS  # noqa: E402
from resishrink.data import inner_split, partition  # noqa: E402
from resishrink.evaluation import region_mae, sparse_regions  # noqa: E402
from resishrink.model import fit_mlp  # noqa: E402
from score_results import aggregate, check_grid, rank_table  # noqa: E402


def test_weighted_median_definition():
    v = np.array([3.0, 1.0, 2.0])
    w = np.array([0.2, 0.2, 0.6])
    # ordered 1,2,3 with weights 0.2, 0.6, 0.2; cumulative 0.2, 0.8, 1.0 -> 2
    assert weighted_median(v, w) == 2.0


def test_alpha_matches_brute_force():
    rng = np.random.default_rng(0)
    r = rng.normal(size=40)
    q = rng.normal(size=40)
    closed = exact_l1_alpha(r, q)
    brute = brute_force_alpha(r, q, grid=4001)
    assert abs(closed - brute) < 5e-4


def test_leave_one_out_excludes_self():
    x = np.array([[0.0], [1.0], [2.0], [10.0]])
    dist = direct_distances(x, x)
    idx = knn_indices(dist, k=2, leave_self=True)
    for i, row in enumerate(idx):
        assert i not in set(row.tolist())
    r = np.array([0.0, 1.0, 2.0, 10.0])
    pred, idx2, _, _ = local_weighted_median(x, r, x, k=1, leave_self=True)
    assert idx2.shape == (4, 1)
    assert all(int(idx2[i, 0]) != i for i in range(4))
    # nearest of 0 is 1, of 10 is 2
    assert pred[0] == 1.0
    assert pred[3] == 2.0


def test_cs_iteration_sane():
    rng = np.random.default_rng(1)
    xf = rng.normal(size=(30, 3))
    residual = rng.normal(size=30)
    xq = rng.normal(size=(8, 3))
    fq = rng.normal(size=8)
    pred = cs_correct_predict(xf, residual, xq, fq, scale=1.0)
    assert pred.shape == (8,)
    assert np.isfinite(pred).all()
    # Zero residuals stay near the base prediction.
    pred0 = cs_correct_predict(xf, np.zeros(30), xq, fq, scale=1.0)
    assert np.allclose(pred0, fq, atol=1e-10)
    # A constant residual on a complete-enough graph moves predictions toward f + r.
    pred1 = cs_correct_predict(xf, np.ones(30), xq, fq, scale=1.0)
    assert np.mean(pred1 - fq) > 0.2


def test_quinlan_leave_one_out_excludes_self():
    x = np.array([[0.0], [0.1], [5.0]])
    y = np.array([1.0, 2.0, 9.0])
    f = np.array([1.5, 1.5, 1.5])
    pred = quinlan_predict(x, y, f, x, f, k=1, leave_self=True)
    # each point's nearest other neighbour composite uses that neighbour's y
    assert pred[0] != y[0] + f[0] - f[0]


def test_num_neighbors_formula():
    assert num_neighbors(100) == min(math.ceil(2 * math.sqrt(100)), 50, 99)


def test_scorer_toy_table():
    rows = []
    # two datasets, two splits, two seeds, three methods
    values = {
        ("d1", "vanilla"): 2.0,
        ("d1", "resishrink"): 1.0,
        ("d1", "quinlan"): 1.5,
        ("d2", "vanilla"): 4.0,
        ("d2", "resishrink"): 5.0,
        ("d2", "quinlan"): 3.0,
    }
    for ds in ("d1", "d2"):
        for split in (101, 202):
            for seed in (11, 22):
                for method in ("vanilla", "resishrink", "quinlan"):
                    base = values[(ds, method)]
                    rows.append({
                        "dataset": ds, "split": split, "seed": seed, "method": method,
                        "overall": base, "sparse": base + 0.1, "dense": base - 0.1,
                        "tuning_mae": base, "seconds": 1.0,
                    })
    df = pd.DataFrame(rows)
    problems = check_grid(df, ("d1", "d2"), (101, 202), (11, 22), ("vanilla", "resishrink", "quinlan"))
    assert problems == []
    cells = aggregate(df)
    table, detail = rank_table(cells, ("vanilla", "resishrink", "quinlan"))
    ranks = table.set_index("method")["overall_rank"]
    # d1: resishrink 1, quinlan 2, vanilla 3; d2: quinlan 1, vanilla 2, resishrink 3
    assert abs(ranks["resishrink"] - 2.0) < 1e-12
    assert abs(ranks["quinlan"] - 1.5) < 1e-12
    assert abs(ranks["vanilla"] - 2.5) < 1e-12
    rel = detail.set_index(["dataset", "method"])["overall_rel"]
    assert abs(rel[("d1", "resishrink")] - (-50.0)) < 1e-12


def _reference_impl():
    from scipy.spatial.distance import cdist

    def wmed(v, w):
        o = np.argsort(v, axis=-1)
        v, w = np.take_along_axis(v, o, -1), np.take_along_axis(w, o, -1)
        c = np.cumsum(w, -1) / w.sum(-1, keepdims=True)
        i = (c < 0.5).sum(-1)
        return np.take_along_axis(v, i[..., None], -1)[..., 0]

    def local(R, r, Q, k, loo=False):
        D = cdist(Q, R)
        if loo:
            np.fill_diagonal(D, np.inf)
        idx = np.argsort(D, 1)[:, :k]
        d = np.take_along_axis(D, idx, 1)
        h = np.where(d > 1e-8, d, np.inf).min(1, keepdims=True)
        h = np.where(np.isfinite(h), h, 1.0)
        return wmed(r[idx], np.exp(-d ** 2 / (2 * h ** 2)))

    def alpha(r, q):
        m = np.abs(q) > 1e-12
        return float(np.clip(wmed(r[m] / q[m], np.abs(q[m])), 0, 1)) if m.any() else 0.0

    def cal(R, r, Q, k):
        return alpha(r, local(R, r, R, k, True)) * local(R, r, Q, k)

    return local, alpha, cal


def test_resishrink_matches_reference_functions():
    local, alpha, cal = _reference_impl()
    rng = np.random.default_rng(7)
    R = rng.normal(size=(25, 4))
    r = rng.normal(size=25)
    Q = rng.normal(size=(6, 4))
    k = num_neighbors(len(R))
    ours, _, _, _ = local_weighted_median(R, r, Q, k, leave_self=False)
    ref = local(R, r, Q, k, loo=False)
    assert np.allclose(ours, ref, atol=1e-10, rtol=1e-10)
    loo_ours, _, _, _ = local_weighted_median(R, r, R, k, leave_self=True)
    loo_ref = local(R, r, R, k, loo=True)
    assert np.allclose(loo_ours, loo_ref, atol=1e-10, rtol=1e-10)
    assert abs(exact_l1_alpha(r, loo_ours) - alpha(r, loo_ref)) < 1e-12
    cal_ours = exact_l1_alpha(r, loo_ours) * ours
    cal_ref = cal(R, r, Q, k)
    assert np.allclose(cal_ours, cal_ref, atol=1e-10, rtol=1e-10)


def test_loo_loss_no_worse_than_endpoints():
    rng = np.random.default_rng(3)
    for _ in range(20):
        r = rng.normal(size=50)
        q = 0.5 * r + rng.normal(size=50)
        loss = lambda a: np.abs(r - a * q).sum()
        assert loss(exact_l1_alpha(r, q)) <= min(loss(0.0), loss(1.0)) + 1e-10


def test_splits_are_disjoint():
    fit, tune, test = inner_split(5000, 800, 101)
    used = np.concatenate([fit, tune, test])
    assert len(fit) == 800 and len(np.unique(used)) == len(used)
    assert np.isin(used, partition(5000)["fitting"]).all()


def test_end_to_end():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = 3 * x[:, 0] + rng.normal(0, 0.1, size=300)
    model = fit_mlp(x[:200], y[:200], x[200:250], y[200:250], seed=0, max_epochs=30)
    g = sensitivity_g(model, model.scaler.transform(x[:200]))
    assert abs(g.mean() - 1) < 1e-9 and int(np.argmax(g)) == 0
    pred, info = resishrink_correct(model, x[:200], y[:200], x[250:])
    assert pred.shape == (50,) and 0 <= info["alpha"] <= 1
    mask, n_sparse = sparse_regions(x[:200], y[:200], x[250:], y[250:])
    assert n_sparse == 60 and set(region_mae(y[250:], pred, mask)) == {"overall", "sparse", "dense"}


def test_controls_share_neighbors_and_weights():
    rng = np.random.default_rng(11)
    R = rng.normal(size=(30, 3))
    r = rng.normal(size=30)
    Q = rng.normal(size=(7, 3))
    k = num_neighbors(len(R))
    values_m, weights_m, idx_m, d_m, h_m = local_neighbor_weights(R, r, Q, k, leave_self=False)
    values_q, weights_q, idx_q, d_q, h_q = local_neighbor_weights(R, r, Q, k, leave_self=False)
    assert np.array_equal(idx_m, idx_q)
    assert np.allclose(weights_m, weights_q)
    med, _, _, _ = local_weighted_median(R, r, Q, k, leave_self=False)
    mean, _, _, _ = local_weighted_mean(R, r, Q, k, leave_self=False)
    assert np.allclose(med, weighted_median(values_m, weights_m))
    total = weights_m.sum(axis=-1)
    assert np.allclose(mean, (values_m * weights_m).sum(axis=-1) / total)


def test_full_and_mean_controls_on_fitted_network():
    torch.set_num_threads(1)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(220, 3))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.2, size=220)
    model = fit_mlp(x[:140], y[:140], x[140:180], y[140:180], seed=1, max_epochs=20)
    pred, info = resishrink_correct(model, x[:140], y[:140], x[180:])
    pred_full, info_full = resishrink_correct(model, x[:140], y[:140], x[180:], alpha_fixed=1.0)
    pred_mean, info_mean = resishrink_correct(model, x[:140], y[:140], x[180:], estimator="mean")
    pred_again, info_again = resishrink_correct(model, x[:140], y[:140], x[180:])
    assert np.allclose(pred, pred_again) and abs(info["alpha"] - info_again["alpha"]) < 1e-15
    assert info_full["alpha"] == 1.0
    assert 0.0 <= info_mean["alpha"] <= 1.0
    pf, _, xs_f = mlp_predict_and_hidden(model, x[:140])
    pq, _, xs_q = mlp_predict_and_hidden(model, x[180:])
    residual = y[:140] - pf
    g = sensitivity_g(model, xs_f)
    uf, uq = xs_f * g, xs_q * g
    k = num_neighbors(len(x[:140]))
    r_hat, _, _, _ = local_weighted_median(uf, residual, uq, k, leave_self=False)
    assert np.allclose(pred_full, pq + r_hat)
    loo_mean, _, _, _ = local_weighted_mean(uf, residual, uf, k, leave_self=True)
    r_mean, _, _, _ = local_weighted_mean(uf, residual, uq, k, leave_self=False)
    alpha_mean = exact_l1_alpha(residual, loo_mean)
    assert abs(info_mean["alpha"] - alpha_mean) < 1e-12
    assert np.allclose(pred_mean, pq + alpha_mean * r_mean)
    assert pred_full.shape == pred.shape == pred_mean.shape


def test_controls_are_registered():
    assert "resishrink_full" in RUN_CONTROLS and "resishrink_mean" in RUN_CONTROLS
    assert "resishrink_full" in SCORE_CONTROLS and "resishrink_mean" in SCORE_CONTROLS
    expanded = expand_methods(["controls"])
    assert "resishrink_full" in expanded and "resishrink_mean" in expanded
    assert "resishrink" not in expanded
    assert "resishrink_full" in GROUPS["controls"] and "resishrink_mean" in GROUPS["controls"]


def test_scorer_aggregates_over_seeds():
    rows = []
    for seed, vanilla, ours in ((11, 2.0, 1.0), (22, 4.0, 3.0)):
        for method, value in (("vanilla", vanilla), ("resishrink", ours), ("resishrink_full", ours + 0.5)):
            rows.append({
                "dataset": "d1", "split": 101, "seed": seed, "method": method,
                "overall": value, "sparse": value, "dense": value,
                "tuning_mae": value, "seconds": 1.0,
            })
    df = pd.DataFrame(rows)
    cells = aggregate(df)
    got = cells.set_index("method")["overall"]
    assert abs(got["vanilla"] - 3.0) < 1e-12
    assert abs(got["resishrink"] - 2.0) < 1e-12
    assert abs(got["resishrink_full"] - 2.5) < 1e-12


def main():
    tests = [
        test_weighted_median_definition,
        test_alpha_matches_brute_force,
        test_leave_one_out_excludes_self,
        test_cs_iteration_sane,
        test_quinlan_leave_one_out_excludes_self,
        test_num_neighbors_formula,
        test_scorer_toy_table,
        test_resishrink_matches_reference_functions,
        test_loo_loss_no_worse_than_endpoints,
        test_splits_are_disjoint,
        test_end_to_end,
        test_controls_share_neighbors_and_weights,
        test_full_and_mean_controls_on_fitted_network,
        test_controls_are_registered,
        test_scorer_aggregates_over_seeds,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    if failed:
        raise SystemExit(f"{failed} tests failed")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
