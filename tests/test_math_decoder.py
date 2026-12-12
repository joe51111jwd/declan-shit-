"""Tests for exact distributional math, weighted median, LOP-CDF pooling, and Bayes calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtri

from x_view_predictor.math_decoder import (
    HORIZON_7D_RATIO,
    HORIZON_24H_RATIO,
    P_21,
    TAU_21,
    decode_bayes_q21,
    evaluate_predictions,
    invert_splitnorm_flop_mixture_q21,
    optimize_lop_weights,
    pool_lop_batch,
    pool_lop_single,
    relative_error,
    scale_horizons_from_48h,
    weighted_median_sprout,
)


def test_tau21_and_p21_sum_to_one() -> None:
    assert len(TAU_21) == 21
    assert len(P_21) == 21
    assert abs(float(np.sum(P_21)) - 1.0) < 1e-12
    assert np.all(P_21 > 0.0)
    assert np.all(np.diff(TAU_21) > 0.0)


def test_relative_error_edge_cases() -> None:
    assert relative_error(10.0, 10.0) == 0.0
    assert relative_error(20.0, 0.0) == pytest.approx(2.0)  # floor max(0, 10) = 10
    assert relative_error(5.0, 5.0) == 0.0
    assert relative_error(15.0, 5.0) == pytest.approx(1.0)  # |15 - 5| / 10
    assert relative_error(100.0, 200.0) == pytest.approx(0.5)
    assert relative_error(50.0, None) is None
    assert relative_error(50.0, float("nan")) is None
    assert relative_error(float("inf"), 100.0) is None


def test_weighted_median_sprout_minimizes_objective() -> None:
    """Exact 1/max(y, 10) weighted median must achieve <= loss of every perturbation."""
    rng = np.random.default_rng(7)
    vals = np.exp(rng.normal(4.5, 1.3, size=45))
    c_star = weighted_median_sprout(vals)
    loss_star = float(np.mean(np.abs(c_star - vals) / np.maximum(vals, 10.0)))

    # Compare against grid around c_star AND against arithmetic mean / unweighted median
    for cand in [float(np.mean(vals)), float(np.median(vals)), c_star * 0.85, c_star * 0.99, c_star * 1.01, c_star * 1.15]:
        loss_c = float(np.mean(np.abs(cand - vals) / np.maximum(vals, 10.0)))
        assert loss_star <= loss_c + 1e-12


def test_weighted_median_small_vs_large_path_parity() -> None:
    rng = np.random.default_rng(123)
    v_large = rng.lognormal(4.0, 1.2, size=80)
    # Force pure-Python small path via 64 elements vs NumPy large path via identical duplicated weights
    v_small = v_large[:40]
    w_ref = weighted_median_sprout(v_small)
    w_dup = weighted_median_sprout(np.concatenate([v_small, v_small]))
    assert abs(w_ref - w_dup) < 1e-9


def test_bayes_calibration_identity_on_lognormal() -> None:
    """Under Y ~ LogNormal(mu, sigma) far above the 10-view floor, exact Bayes optimum is
    `exp(mu - sigma^2)` and satisfies `P(Y > y_hat) = (1 + MAPE)/2` AND `P_w(Y > y_hat) = 0.50`!
    """
    mu, sigma = 6.5, 0.85
    rng = np.random.default_rng(42)
    y_samp = np.exp(rng.normal(mu, sigma, size=100_000))

    # Build exact 21-quantile grid for LogNormal(mu, sigma)
    q21 = np.exp(mu + sigma * ndtri(TAU_21))
    y_hat = float(decode_bayes_q21(q21))
    analytic_opt = math.exp(mu - sigma * sigma)
    # Discrete 21-point grid matches continuous analytic optimum closely (< 2.5%)
    assert abs(y_hat - analytic_opt) / analytic_opt < 0.025

    # Verify distribution-free first-order calibration law on large Monte Carlo draw
    inv_w = 1.0 / np.maximum(y_samp, 10.0)
    p_w_exceed = float(np.sum(inv_w * (y_samp > y_hat)) / np.sum(inv_w))
    assert abs(p_w_exceed - 0.50) < 0.015

    mape = float(np.mean(np.abs(y_hat - y_samp) / np.maximum(y_samp, 10.0)))
    p_exceed = float(np.mean(y_samp > y_hat))
    assert abs(p_exceed - 0.5 * (1.0 + mape)) < 0.015


def test_lop_cdf_single_vs_batch_parity_and_zero_weight_invariance() -> None:
    rng = np.random.default_rng(99)
    n, m = 60, 4
    q_list = []
    for _ in range(m):
        mu = rng.uniform(0.5, 7.0, size=(n, 1))
        sig = rng.uniform(0.2, 1.4, size=(n, 1))
        q = np.maximum(0.0, np.expm1(np.clip(mu + sig * ndtri(TAU_21)[None, :], 0.0, 16.0)))
        q_list.append(q)

    weights = [0.0, 0.45, 0.35, 0.20]
    p_batch, q_batch = pool_lop_batch(q_list, weights, chunk_size=17, return_q21=True)
    assert q_batch is not None

    # Single-post parity against batch and against exact weighted_median_sprout
    for i in range(10):
        p_s, q_s = pool_lop_single([q[i] for q in q_list], weights)
        assert abs(p_s - p_batch[i]) < 1e-8
        assert float(np.max(np.abs(q_s - q_batch[i]))) < 1e-8

        vals = np.concatenate([q_list[j][i] for j in range(m)])
        cnts = np.concatenate([weights[j] * P_21 for j in range(m)])
        p_ref = weighted_median_sprout([], extra_vals=vals, extra_counts=cnts)
        assert abs(p_s - p_ref) < 1e-8

    # Zero-weight model invariance
    p_drop, q_drop = pool_lop_batch(q_list[1:], [0.45, 0.35, 0.20], return_q21=True)
    assert q_drop is not None
    assert float(np.max(np.abs(p_batch - p_drop))) < 1e-8
    assert float(np.max(np.abs(q_batch - q_drop))) < 1e-8


def test_splitnorm_flop_mixture_and_optimize_lop_weights() -> None:
    rng = np.random.default_rng(11)
    n = 300
    la = rng.uniform(2.0, 6.0, size=n)
    q1 = invert_splitnorm_flop_mixture_q21(
        la, np.zeros(n), np.full(n, 0.7), np.full(n, 0.9), np.full(n, 0.12), np.full(n, 1.8), w_flop=0.5, tail_type="normal"
    )
    q2 = invert_splitnorm_flop_mixture_q21(
        la, np.full(n, 0.5), np.full(n, 0.8), np.full(n, 1.0), np.zeros(n), np.ones(n), w_flop=0.0, tail_type="laplace"
    )
    assert np.all(np.diff(q1, axis=1) >= -1e-9)
    assert np.all(np.diff(q2, axis=1) >= -1e-9)

    y_true = np.expm1(la + rng.normal(0.0, 0.75, size=n))
    w_opt = optimize_lop_weights([q1, q2], y_true, l2_reg=0.001)
    assert abs(float(np.sum(w_opt)) - 1.0) < 1e-9
    assert np.all(w_opt >= 0.0)


def test_horizon_scaling_and_evaluate_predictions() -> None:
    v24, v48, v7d = scale_horizons_from_48h(1000.0)
    assert v24 == pytest.approx(1000.0 * HORIZON_24H_RATIO)
    assert v48 == pytest.approx(1000.0)
    assert v7d == pytest.approx(1000.0 * HORIZON_7D_RATIO)

    y = np.array([20.0, 50.0, 100.0, 200.0, 400.0, 30.0, 80.0, 160.0, 320.0, 600.0])
    p = y * 0.9
    acc = np.array(["a"] * 5 + ["b"] * 5)
    m = evaluate_predictions(y, p, account_ids=acc, baseline_recent_mean_sre=0.50)
    assert m["sre"] == pytest.approx(0.10, abs=1e-6)
    assert m["spearman_u"] == pytest.approx(1.0, abs=1e-6)
    assert m["ratio_vs_mean"] == pytest.approx(5.0, abs=1e-6)
    assert m["log1p_mape"] < 0.05

    # Anti-gaming: constant predictions must yield spearman_u == 0.0 (never NaN)
    m_const = evaluate_predictions(y, np.full_like(y, 100.0), account_ids=acc)
    assert m_const["spearman_u"] == 0.0
