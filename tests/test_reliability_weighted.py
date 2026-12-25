"""Checks for Revision 2 unscreened generation and reliability-weighted fitting."""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graphcal.reliability_weighted import (
    BETA_SYN,
    ReliabilityWeightedGenerator,
    beta_syn_default,
    fit_mlp_reliability,
)


def _synthetic_table(n: int = 80, d: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    # A sparse tail so the 30th-percentile rule produces anchors.
    X[: max(8, n // 10)] += 4.0
    y = 1.4 * X[:, 0] - 0.7 * X[:, 1] + 0.3 * rng.normal(size=n)
    return X.astype(np.float64), y.astype(np.float64)


def test_unscreened_generator_emits_sum_of_budgets():
    X, y = _synthetic_table()
    gen = ReliabilityWeightedGenerator(random_state=11)
    result = gen.generate(X, y)
    sum_budget = int(result.budgets.sum())
    # GraphCal hops always contain the source anchor, so every budgeted
    # anchor emits exactly b_i unscreened rows. An empty hop would emit 0
    # because the local Gaussian and kernel objects would be undefined.
    assert result.diagnostics["empty_hop_anchors"] == 0
    assert result.X_syn.shape[0] == result.y_syn.shape[0] == result.r.shape[0] == result.anchors.shape[0]
    assert result.y_syn.size == sum_budget
    assert result.diagnostics["n_syn"] == sum_budget
    assert result.diagnostics["sum_budget"] == sum_budget
    assert result.diagnostics["screens"] is False
    assert result.diagnostics["farthest_point"] is False
    assert result.diagnostics["gamma"] == 1.0
    assert result.diagnostics["kappa"] == 2.0
    assert np.isfinite(result.X_syn).all() and np.isfinite(result.y_syn).all()


def test_reliability_weights_lie_in_unit_interval_and_report_mean():
    X, y = _synthetic_table()
    result = ReliabilityWeightedGenerator(random_state=13).generate(X, y)
    assert result.r.size == result.y_syn.size
    assert result.r.size > 0
    assert np.all(result.r > 0.0) and np.all(result.r <= 1.0)
    mean_r = float(np.mean(result.r))
    assert result.diagnostics["mean_r"] == pytest.approx(mean_r)
    assert 0.0 < mean_r <= 1.0


def test_cat_mask_uses_numerical_columns_only_when_available():
    X, y = _synthetic_table(d=5)
    cat_mask = np.array([False, False, False, True, True])
    mixed = ReliabilityWeightedGenerator(random_state=17).generate(X, y, cat_mask=cat_mask)
    numeric = ReliabilityWeightedGenerator(random_state=17).generate(X, y, cat_mask=None)
    assert mixed.diagnostics["d_num"] == 3
    assert numeric.diagnostics["d_num"] == 5
    assert mixed.y_syn.size == numeric.y_syn.size
    all_cat = ReliabilityWeightedGenerator(random_state=17).generate(
        X, y, cat_mask=np.ones(5, dtype=bool),
    )
    assert all_cat.diagnostics["d_num"] == 0
    assert all_cat.r.size == mixed.r.size
    assert np.all(all_cat.r > 0.0) and np.all(all_cat.r <= 1.0)


def test_tiny_reliability_train_produces_finite_predictions():
    X, y = _synthetic_table(n=64, d=3, seed=3)
    split = 48
    generated = ReliabilityWeightedGenerator(random_state=5).generate(X[:split], y[:split])
    model = fit_mlp_reliability(
        X[:split],
        y[:split],
        X[split:],
        y[split:],
        seed=5,
        x_syn=generated.X_syn,
        y_syn=generated.y_syn,
        r=generated.r,
        configuration=0,
        learning_rate=1e-3,
        max_epochs=3,
    )
    pred = model.predict(X[split:])
    assert pred.shape == y[split:].shape
    assert np.isfinite(pred).all()
    assert model.history
    assert math.isfinite(model.history[-1]["tuning_mae"])


def test_zero_synthetic_rows_train_on_real_mae_only():
    X, y = _synthetic_table(n=40, d=3, seed=9)
    model = fit_mlp_reliability(
        X[:30],
        y[:30],
        X[30:],
        y[30:],
        seed=9,
        x_syn=np.empty((0, 3)),
        y_syn=np.empty((0,)),
        r=np.empty((0,)),
        max_epochs=2,
    )
    pred = model.predict(X[30:])
    assert np.isfinite(pred).all()


def test_beta_syn_is_locked_at_quarter():
    assert BETA_SYN == 0.25
    assert beta_syn_default() == 0.25
    default = inspect.signature(fit_mlp_reliability).parameters["beta_syn"].default
    assert default == 0.25
    X, y = _synthetic_table(n=36, d=3, seed=1)
    with pytest.raises(ValueError, match="locked"):
        fit_mlp_reliability(
            X[:24],
            y[:24],
            X[24:],
            y[24:],
            seed=1,
            max_epochs=1,
            beta_syn=0.5,
        )
