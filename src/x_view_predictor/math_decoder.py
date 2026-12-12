"""Exact distributional decoding, LOP-CDF pooling, metrics, and X horizon scaling.

Core mathematical invariants:
- Canonical 21-quantile grid `TAU_21` with exact midpoint probability masses `P_21`.
- Exact minimizer of Sprout's `E[|y_hat - Y| / max(Y, 10)]` via `1 / max(Y, 10)` weighted median
  (supports optional exponential recency decay `exp(-ln(2) * age_days / HL)`).
- Exact `21 * M`-atom Linear Opinion Pool in CDF probability space (`pool_lop_single`,
  `pool_lop_batch`) decoded ONCE via the Bayes-optimal `1 / max(Y, 10)` decoder.
- Split-{Normal, Laplace} + Explicit Flop-Tail Mixture CDF inversion on `TAU_21`.
- X 8-hour half-life horizon scaling (`24h = 0.89 * 48h`, `7d = 1.04 * 48h`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

TAU_21: np.ndarray = np.array(
    [
        0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50,
        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975,
    ],
    dtype=np.float64,
)

# X empirical 8h-half-life view saturation curve relative to 48h settled views.
# Note: (1 - 2^(-24/8)) / (1 - 2^(-48/8)) = 0.875 / 0.984375 = 0.8889 -> 0.89;
# 7d adds ~4% long-tail profile/search impressions beyond 48h -> 1.04.
HORIZON_24H_RATIO: float = 0.89
HORIZON_7D_RATIO: float = 1.04


def _compute_tau_masses(tau: np.ndarray) -> np.ndarray:
    p = np.empty(len(tau), dtype=np.float64)
    p[0] = 0.5 * (tau[0] + tau[1])
    p[1:-1] = 0.5 * (tau[2:] - tau[:-2])
    p[-1] = 1.0 - 0.5 * (tau[-2] + tau[-1])
    return p


P_21: np.ndarray = _compute_tau_masses(TAU_21)


def relative_error(guess: float, actual: float | int | None) -> float | None:
    """Exact Sprout relativeError = |guess - actual| / max(actual, 10)."""
    if actual is None or isinstance(actual, bool):
        return None
    fa = float(actual)
    fg = float(guess)
    if not (math.isfinite(fa) and math.isfinite(fg)):
        return None
    return abs(fg - fa) / max(fa, 10.0)


def sprout_relative_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Sprout relative error over arrays."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(p - y) / np.maximum(y, 10.0)))


def scale_horizons_from_48h(views_48h: float) -> tuple[float, float, float]:
    """Return `(views_24h, views_48h, views_7d)` using X's 8h-half-life saturation curve."""
    v48 = max(0.0, float(views_48h))
    return v48 * HORIZON_24H_RATIO, v48, v48 * HORIZON_7D_RATIO


def weighted_median_sprout(
    values: Sequence[float] | np.ndarray,
    extra_vals: Sequence[float] | np.ndarray | None = None,
    extra_counts: Sequence[float] | np.ndarray | None = None,
    time_weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Exact minimizer of mean(|c - y_j| / max(y_j, 10)) via 1/max(y_j, 10) weighted median.

    Optional `time_weights` multiplies each observation's `1/max(y_j, 10)` weight by an
    exponential recency decay factor. Optional `(extra_vals, extra_counts)` injects
    Empirical Bayes pseudo-observations weighted by `extra_counts[k] / max(extra_vals[k], 10)`.
    """
    n_v = len(values)
    n_e = 0 if extra_vals is None else len(extra_vals)
    total_n = n_v + n_e
    if total_n == 0:
        return 10.0

    if total_n <= 64:
        pairs: list[tuple[float, float]] = []
        total_w = 0.0
        if time_weights is None:
            for x in values:
                fx = max(0.0, float(x))
                w = 1.0 / (fx if fx > 10.0 else 10.0)
                pairs.append((fx, w))
                total_w += w
        else:
            for x, tw in zip(values, time_weights, strict=True):
                fx = max(0.0, float(x))
                w = max(0.0, float(tw)) / (fx if fx > 10.0 else 10.0)
                pairs.append((fx, w))
                total_w += w

        if n_e > 0 and extra_vals is not None:
            if extra_counts is None:
                for x in extra_vals:
                    fx = max(0.0, float(x))
                    w = 1.0 / (fx if fx > 10.0 else 10.0)
                    pairs.append((fx, w))
                    total_w += w
            else:
                for x, c in zip(extra_vals, extra_counts, strict=True):
                    fx = max(0.0, float(x))
                    w = max(0.0, float(c)) / (fx if fx > 10.0 else 10.0)
                    pairs.append((fx, w))
                    total_w += w

        pairs.sort(key=lambda t: t[0])
        if total_w <= 0.0:
            mid = total_n // 2
            return pairs[mid][0] if (total_n % 2 == 1) else 0.5 * (pairs[mid - 1][0] + pairs[mid][0])

        half = 0.5 * total_w
        tol = 1e-12 * total_w
        cum = 0.0
        for idx, (val, w) in enumerate(pairs):
            cum += w
            if cum >= half - tol:
                if abs(cum - half) <= tol and idx + 1 < total_n:
                    j = idx + 1
                    while j < total_n and pairs[j][1] <= 0.0:
                        j += 1
                    if j < total_n:
                        return 0.5 * (val + pairs[j][0])
                return val
        return pairs[-1][0]

    v = np.maximum(np.asarray(values, dtype=np.float64), 0.0) if n_v > 0 else np.empty(0, dtype=np.float64)
    if n_v > 0:
        tw_arr = np.ones(n_v, dtype=np.float64) if time_weights is None else np.maximum(np.asarray(time_weights, dtype=np.float64), 0.0)
        w = tw_arr / np.maximum(v, 10.0)
    else:
        w = np.empty(0, dtype=np.float64)

    if n_e > 0 and extra_vals is not None:
        ev = np.maximum(np.asarray(extra_vals, dtype=np.float64), 0.0)
        ec = np.ones(n_e, dtype=np.float64) if extra_counts is None else np.maximum(np.asarray(extra_counts, dtype=np.float64), 0.0)
        ew = ec / np.maximum(ev, 10.0)
        v = np.concatenate((v, ev)) if n_v > 0 else ev
        w = np.concatenate((w, ew)) if n_v > 0 else ew

    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    total_w = float(np.sum(w_s))
    if total_w <= 0.0:
        return float(np.median(v_s))

    cum = np.cumsum(w_s) / total_w
    idx = int(np.searchsorted(cum, 0.5 - 1e-12, side="left"))
    if idx >= len(v_s):
        return float(v_s[-1])
    if abs(cum[idx] - 0.5) <= 1e-12 and idx + 1 < len(v_s):
        j = idx + 1
        while j < len(v_s) and w_s[j] <= 0.0:
            j += 1
        if j < len(v_s):
            return float(0.5 * (v_s[idx] + v_s[j]))
    return float(v_s[idx])


def enforce_monotonic_q21(q: np.ndarray, *, method: str = "accumulate") -> np.ndarray:
    """Ensure non-negative, non-decreasing 21-quantile array of shape `(..., 21)`."""
    arr = np.maximum(0.0, np.asarray(q, dtype=np.float64))
    if method == "sort":
        return np.sort(arr, axis=-1)
    if method == "accumulate":
        return np.maximum.accumulate(arr, axis=-1)
    raise ValueError(f"Unknown monotonicity method: {method}")


def decode_lop_atoms_exact(q_sorted: np.ndarray, p_atom: np.ndarray) -> np.ndarray:
    """Exact vectorized `1/max(Y, 10)` weighted median on pre-sorted atoms `(N, K)`."""
    q64 = np.asarray(q_sorted, dtype=np.float64)
    p64 = np.asarray(p_atom, dtype=np.float64)
    n, k = q64.shape
    w = p64 / np.maximum(q64, 10.0)
    cum = np.cumsum(w, axis=1)
    tot = cum[:, -1:]
    half = 0.5 * tot
    tol = 1e-12 * tot

    idx = np.argmax(cum >= (half - tol), axis=1)
    rows = np.arange(n)
    out = q64[rows, idx].copy()

    at_tie = (np.abs(cum[rows, idx] - half[:, 0]) <= tol[:, 0]) & (idx + 1 < k)
    if np.any(at_tie):
        for r, i in zip(rows[at_tie], idx[at_tie], strict=True):
            j = int(i) + 1
            while j < k and w[r, j] <= 0.0:
                j += 1
            if j < k:
                out[r] = 0.5 * (q64[r, i] + q64[r, j])
    return out


def decode_bayes_q21(q: np.ndarray, *, enforce_mono: str = "accumulate") -> np.ndarray:
    """Exact vectorized `1/max(Y, 10)` Bayes decoder from `TAU_21` quantiles `(N, 21)` or `(21,)`."""
    q_arr = np.asarray(q, dtype=np.float64)
    single = q_arr.ndim == 1
    if single:
        q_arr = q_arr[None, :]
    if q_arr.shape[1] != 21:
        raise ValueError(f"Expected shape (N, 21), got {q_arr.shape}")
    q_m = enforce_monotonic_q21(q_arr, method=enforce_mono)
    p_mat = np.broadcast_to(P_21[None, :], q_m.shape)
    out = decode_lop_atoms_exact(q_m, p_mat)
    return np.asarray(out[0], dtype=np.float64) if single else out


def _extract_q21_from_sorted_log(u_sorted: np.ndarray, p_atom: np.ndarray) -> np.ndarray:
    """Interpolate pooled `TAU_21` quantiles from sorted `log1p`-atoms `(N, K)` (zero-mass safe)."""
    m_rows, m_tot = u_sorted.shape
    p_sum = np.sum(p_atom, axis=1, keepdims=True)
    pn = p_atom / np.maximum(p_sum, 1e-15)
    pos = pn > 1e-15
    cdf_mid = np.cumsum(pn, axis=1) - 0.5 * pn

    col_ids = np.arange(m_tot, dtype=np.int32)[None, :]
    prev_pos = np.maximum.accumulate(np.where(pos, col_ids, -1), axis=1)
    first_pos = np.argmax(pos, axis=1)
    last_pos = (m_tot - 1) - np.argmax(pos[:, ::-1], axis=1)

    u_q = np.empty((m_rows, 21), dtype=np.float64)
    r_v = np.arange(m_rows)
    for t_idx, t_val in enumerate(TAU_21):
        hit = pos & (cdf_mid >= t_val)
        any_hit = np.any(hit, axis=1)
        hi_i = np.where(any_hit, np.argmax(hit, axis=1), last_pos)
        lo_raw = prev_pos[r_v, np.maximum(hi_i - 1, 0)]
        at_first = (~any_hit) | (hi_i <= first_pos) | (lo_raw < 0)
        lo_i = np.where(at_first, hi_i, lo_raw)

        c_lo = cdf_mid[r_v, lo_i]
        c_hi = cdf_mid[r_v, hi_i]
        u_lo = u_sorted[r_v, lo_i]
        u_hi = u_sorted[r_v, hi_i]
        dc = c_hi - c_lo
        frac = np.where(dc > 1e-12, np.clip((t_val - c_lo) / np.maximum(dc, 1e-12), 0.0, 1.0), 0.0)
        u_interp = u_lo + frac * (u_hi - u_lo)
        u_interp = np.where(
            hi_i <= first_pos,
            u_sorted[r_v, first_pos],
            np.where(~any_hit, u_sorted[r_v, last_pos], u_interp),
        )
        u_q[:, t_idx] = u_interp

    return enforce_monotonic_q21(np.expm1(np.clip(u_q, 0.0, 18.0)), method="accumulate")


def _mixture_log_median(u_sorted: np.ndarray, p_atom: np.ndarray) -> np.ndarray:
    """Fast exact weighted median of sorted `log1p`-atoms `(N, K)`."""
    n, m_tot = u_sorted.shape
    pn = p_atom / np.maximum(np.sum(p_atom, axis=1, keepdims=True), 1e-15)
    pos = pn > 1e-15
    cdf_mid = np.cumsum(pn, axis=1) - 0.5 * pn
    col_ids = np.arange(m_tot, dtype=np.int32)[None, :]
    prev_pos = np.maximum.accumulate(np.where(pos, col_ids, -1), axis=1)
    first_pos = np.argmax(pos, axis=1)
    last_pos = (m_tot - 1) - np.argmax(pos[:, ::-1], axis=1)

    r_v = np.arange(n)
    hit = pos & (cdf_mid >= 0.5)
    any_hit = np.any(hit, axis=1)
    hi_i = np.where(any_hit, np.argmax(hit, axis=1), last_pos)
    lo_raw = prev_pos[r_v, np.maximum(hi_i - 1, 0)]
    lo_i = np.where((~any_hit) | (hi_i <= first_pos) | (lo_raw < 0), hi_i, lo_raw)
    dc = cdf_mid[r_v, hi_i] - cdf_mid[r_v, lo_i]
    frac = np.where(dc > 1e-12, np.clip((0.5 - cdf_mid[r_v, lo_i]) / np.maximum(dc, 1e-12), 0.0, 1.0), 0.0)
    u50 = u_sorted[r_v, lo_i] + frac * (u_sorted[r_v, hi_i] - u_sorted[r_v, lo_i])
    return np.where(hi_i <= first_pos, u_sorted[r_v, first_pos], np.where(~any_hit, u_sorted[r_v, last_pos], u50))


def pool_lop_single(
    q21_per_model: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    gamma: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Single-post (`N=1`) exact `21*M`-atom LOP-CDF pooler + Bayes decoder (`< 0.15 ms`)."""
    m_models = len(q21_per_model)
    if m_models == 0:
        raise ValueError("q21_per_model must be non-empty")
    if weights is None:
        w = np.full(m_models, 1.0 / m_models, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        w_sum = float(np.sum(w))
        w = (w / w_sum) if w_sum > 1e-15 else np.full(m_models, 1.0 / m_models, dtype=np.float64)

    q_flat = np.concatenate([np.maximum(np.asarray(q, dtype=np.float64).ravel(), 0.0) for q in q21_per_model])
    p_flat = np.concatenate([wk * P_21 for wk in w])
    keep = p_flat > 1e-15
    q_flat = q_flat[keep]
    p_flat = p_flat[keep]

    order = np.argsort(q_flat, kind="quicksort")
    q_s = q_flat[order]
    p_s = p_flat[order]
    u_s = np.log1p(q_s)

    if abs(float(gamma) - 1.0) > 1e-9:
        cdf_mid = np.cumsum(p_s) - 0.5 * p_s
        u50 = float(np.interp(0.5, cdf_mid, u_s))
        u_s = u50 + float(gamma) * (u_s - u50)
        q_s = np.maximum(0.0, np.expm1(np.clip(u_s, 0.0, 18.0)))

    pred = float(decode_lop_atoms_exact(q_s[None, :], p_s[None, :])[0])
    cdf_mid = np.cumsum(p_s) - 0.5 * p_s
    u_q21 = np.interp(TAU_21, cdf_mid, u_s)
    q21 = enforce_monotonic_q21(np.expm1(np.clip(u_q21, 0.0, 18.0)), method="accumulate")
    return pred, q21


def pool_lop_batch(
    q21_list: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    gamma: float | np.ndarray = 1.0,
    chunk_size: int = 32_000,
    return_q21: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Chunked, memory-safe exact `21*M`-atom LOP-CDF batch pooling + Bayes decoding."""
    m_models = len(q21_list)
    if m_models == 0:
        raise ValueError("q21_list must be non-empty")
    if weights is None:
        w = np.full(m_models, 1.0 / m_models, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        w_sum = float(np.sum(w))
        w = (w / w_sum) if w_sum > 1e-15 else np.full(m_models, 1.0 / m_models, dtype=np.float64)

    active = [i for i in range(m_models) if w[i] > 1e-12] or list(range(m_models))
    q_act = [np.asarray(q21_list[i], dtype=np.float64) for i in active]
    w_act = w[active]
    w_act /= float(np.sum(w_act))

    n = q_act[0].shape[0]
    preds_out = np.empty(n, dtype=np.float64)
    q_out = np.empty((n, 21), dtype=np.float64) if return_q21 else None
    atom_p_cols = np.concatenate([wk * P_21 for wk in w_act]).astype(np.float64)

    gamma_is_vec = np.ndim(gamma) > 0
    gamma_arr = np.asarray(gamma, dtype=np.float64) if gamma_is_vec else None
    gamma_scalar = float(gamma) if not gamma_is_vec else 1.0
    do_gamma = gamma_is_vec or abs(gamma_scalar - 1.0) > 1e-9

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        m_rows = end - start
        q_blk = np.concatenate([np.maximum(q[start:end], 0.0) for q in q_act], axis=1)
        order = np.argsort(q_blk, axis=1, kind="quicksort")
        rows = np.arange(m_rows)[:, None]
        q_sorted = q_blk[rows, order]
        p_sorted = atom_p_cols[order]

        u_sorted = np.log1p(q_sorted) if (do_gamma or return_q21) else None
        if do_gamma and u_sorted is not None:
            u50 = _mixture_log_median(u_sorted, p_sorted)
            g_c = gamma_arr[start:end, None] if (gamma_is_vec and gamma_arr is not None) else gamma_scalar
            u_sorted = u50[:, None] + g_c * (u_sorted - u50[:, None])
            q_sorted = np.maximum(0.0, np.expm1(np.clip(u_sorted, 0.0, 18.0)))

        preds_out[start:end] = decode_lop_atoms_exact(q_sorted, p_sorted)
        if return_q21 and q_out is not None and u_sorted is not None:
            q_out[start:end] = _extract_q21_from_sorted_log(u_sorted, p_sorted)

    return preds_out, q_out


def optimize_lop_weights(
    q21_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    *,
    l2_reg: float = 0.002,
    max_rows: int = 12_000,
    seed: int = 42,
) -> np.ndarray:
    """Fit regularized simplex weights for `LOP-CDF` strictly on OOF predictions."""
    m = len(q21_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    if n > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_rows, replace=False))
        q_sub = [np.asarray(q[idx], dtype=np.float32) for q in q21_list]
        y_sub = y[idx]
    else:
        q_sub = [np.asarray(q, dtype=np.float32) for q in q21_list]
        y_sub = y

    # Pre-sort atoms ONCE for fast evaluation across candidate weights
    q_all = np.concatenate([np.maximum(q, np.float32(0.0)) for q in q_sub], axis=1)
    order = np.argsort(q_all, axis=1, kind="quicksort")
    rows = np.arange(len(y_sub))[:, None]
    q_sorted = q_all[rows, order]
    base_mid = np.repeat(np.arange(m, dtype=np.uint8), 21)[order]
    base_w = (np.tile(P_21.astype(np.float32), m)[order]) / np.maximum(q_sorted, np.float32(10.0))
    denom = np.maximum(y_sub, 10.0)
    r_idx = np.arange(len(y_sub))
    w_unif = np.full(m, 1.0 / m, dtype=np.float64)

    def _obj_w(w: np.ndarray) -> float:
        w32 = (w / max(float(np.sum(w)), 1e-12)).astype(np.float32)
        cum = np.cumsum(base_w * w32[base_mid], axis=1, dtype=np.float32)
        pick = np.argmax(cum >= np.float32(0.5) * cum[:, -1:], axis=1)
        preds = q_sorted[r_idx, pick].astype(np.float64)
        sre = float(np.mean(np.abs(preds - y_sub) / denom))
        diff = w - w_unif
        return sre + l2_reg * float(np.dot(diff, diff))

    # Multi-start: uniform + best single + softmax over singles
    single_sres = np.array([_obj_w(np.eye(m)[j]) for j in range(m)], dtype=np.float64)
    logits = -60.0 * (single_sres - np.min(single_sres))
    w_sm = np.exp(logits - np.max(logits))
    w_sm /= np.sum(w_sm)

    best_w = w_unif.copy()
    best_v = _obj_w(best_w)
    for cand in (w_sm, np.eye(m)[int(np.argmin(single_sres))]):
        v = _obj_w(cand)
        if v < best_v:
            best_v, best_w = v, cand.copy()

    # Coordinate line search + Nelder-Mead logit polish
    for step_grid in ((0.08, 0.20, 0.40, -0.50), (0.04, 0.12, -0.35)):
        for j in np.argsort(single_sres):
            for frac in step_grid:
                if frac > 0:
                    cand = (1.0 - frac) * best_w
                    cand[j] += frac
                else:
                    if best_w[j] <= 1e-4 or best_w[j] >= 1.0 - 1e-4:
                        continue
                    cand = best_w.copy()
                    new_wj = best_w[j] * (1.0 + frac)
                    cand[j] = 0.0
                    cand *= (1.0 - new_wj) / max(float(np.sum(cand)), 1e-12)
                    cand[j] = new_wj
                v = _obj_w(cand)
                if v < best_v - 1e-7:
                    best_v, best_w = v, cand

    w_eps = np.clip(best_w, 1e-3, 1.0)
    w_eps /= np.sum(w_eps)
    th0 = np.log(w_eps[1:]) - np.log(w_eps[0])

    def _logit_obj(th: np.ndarray) -> float:
        full = np.empty(m, dtype=np.float64)
        full[0] = 0.0
        full[1:] = np.clip(th, -10.0, 10.0)
        full -= np.max(full)
        ew = np.exp(full)
        ew /= np.sum(ew)
        return _obj_w(ew)

    res = minimize(_logit_obj, th0, method="Nelder-Mead", options={"maxfev": 100})
    full = np.empty(m, dtype=np.float64)
    full[0] = 0.0
    full[1:] = np.clip(res.x, -10.0, 10.0)
    full -= np.max(full)
    w_pol = np.exp(full)
    w_pol /= np.sum(w_pol)
    if _obj_w(w_pol) < best_v:
        best_w = w_pol
    best_w = np.where(best_w < 1e-3, 0.0, best_w)
    best_w /= float(np.sum(best_w))
    return best_w


def invert_splitnorm_flop_mixture_q21(
    log1p_anchor: np.ndarray,
    mu_r: np.ndarray,
    sigma_l: np.ndarray,
    sigma_r: np.ndarray,
    p_flop: np.ndarray,
    d_flop: np.ndarray,
    *,
    c_l: float = 1.0,
    c_r: float = 1.0,
    w_flop: float = 1.0,
    sigma_flop: float = 0.45,
    mu_shift: float = 0.0,
    tail_type: str = "normal",
    n_iter: int = 24,
) -> np.ndarray:
    """Invert Asymmetric Split-{Normal,Laplace} + Flop-Tail Mixture CDF onto `TAU_21`."""
    la = np.asarray(log1p_anchor, dtype=np.float64)
    mu = np.asarray(mu_r, dtype=np.float64) + float(mu_shift)
    s_l = np.clip(np.asarray(sigma_l, dtype=np.float64) * float(c_l), 0.05, 4.0)
    s_r = np.clip(np.asarray(sigma_r, dtype=np.float64) * float(c_r), 0.05, 4.0)
    pi = np.clip(np.asarray(p_flop, dtype=np.float64) * float(w_flop), 0.0, 0.85)
    mu_f = -np.maximum(0.0, np.asarray(d_flop, dtype=np.float64))
    sf = max(float(sigma_flop), 0.10)

    n = len(la)
    inv_s2 = 1.0 / math.sqrt(2.0)
    if float(w_flop) <= 1e-12:
        if tail_type == "normal":
            z_tau = ndtri(TAU_21)[None, :]
            r_q = mu[:, None] + np.where(z_tau < 0.0, s_l[:, None] * z_tau, s_r[:, None] * z_tau)
        elif tail_type == "laplace":
            t = TAU_21[None, :]
            r_q = mu[:, None] + np.where(
                t < 0.5,
                (s_l[:, None] * inv_s2) * np.log(2.0 * t),
                -(s_r[:, None] * inv_s2) * np.log(2.0 * (1.0 - t)),
            )
        else:
            raise ValueError(f"Unknown tail_type: {tail_type}")
        return np.maximum(0.0, np.expm1(np.clip(la[:, None] + r_q, 0.0, 18.0)))

    q_out = np.empty((n, 21), dtype=np.float64)
    tau_row = TAU_21[None, :]
    chunk = 40_000
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        la_c = la[start:end, None]
        mu_c = mu[start:end, None]
        sl_c = s_l[start:end, None]
        sr_c = s_r[start:end, None]
        pi_c = pi[start:end, None]
        muf_c = mu_f[start:end, None]

        lo = np.maximum(np.minimum(mu_c - 6.0 * sl_c, muf_c - 4.0 * sf), -la_c - 1.0)
        hi = np.minimum(np.maximum(mu_c + 6.0 * sr_c, muf_c + 4.0 * sf), 18.5 - la_c)
        lo = np.minimum(lo, hi - 0.1)

        lo_m = np.broadcast_to(lo, (end - start, 21)).copy()
        hi_m = np.broadcast_to(hi, (end - start, 21)).copy()
        for _ in range(n_iter):
            mid = 0.5 * (lo_m + hi_m)
            diff = mid - mu_c
            if tail_type == "normal":
                f_bulk = ndtr(np.where(diff <= 0.0, diff / sl_c, diff / sr_c))
            else:
                f_bulk = np.where(
                    diff <= 0.0,
                    0.5 * np.exp(np.clip(diff / (sl_c * inv_s2), -50.0, 0.0)),
                    1.0 - 0.5 * np.exp(np.clip(-diff / (sr_c * inv_s2), -50.0, 0.0)),
                )
            f_mix = (1.0 - pi_c) * f_bulk + pi_c * ndtr((mid - muf_c) / sf)
            go_right = f_mix < tau_row
            lo_m = np.where(go_right, mid, lo_m)
            hi_m = np.where(go_right, hi_m, mid)

        r_q = 0.5 * (lo_m + hi_m)
        q_out[start:end] = np.maximum(0.0, np.expm1(np.clip(la_c + r_q, 0.0, 18.0)))
    return enforce_monotonic_q21(q_out, method="accumulate")


def shift_q21_to_match_pred(q_base: np.ndarray, target_preds: np.ndarray, *, n_iter: int = 16) -> np.ndarray:
    """Shift a `TAU_21` matrix in `log1p`-space so its Bayes decode matches `target_preds`."""
    q0 = enforce_monotonic_q21(q_base, method="accumulate")
    tgt = np.maximum(np.asarray(target_preds, dtype=np.float64), 0.0)
    u0 = np.log1p(q0)
    lo = np.full(len(tgt), -5.0, dtype=np.float64)
    hi = np.full(len(tgt), 5.0, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        qm = np.maximum(0.0, np.expm1(np.clip(u0 + mid[:, None], 0.0, 18.0)))
        pm = decode_bayes_q21(qm, enforce_mono="accumulate")
        go_right = pm < tgt
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)
    sh = 0.5 * (lo + hi)
    return enforce_monotonic_q21(np.expm1(np.clip(u0 + sh[:, None], 0.0, 18.0)), method="accumulate")


def _fast_rank_avg(x: np.ndarray) -> np.ndarray:
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=np.float64)
    if n <= 1 or np.all(xs[1:] != xs[:-1]):
        ranks[order] = np.arange(1.0, n + 1.0, dtype=np.float64)
        return ranks
    obs = np.empty(n, dtype=bool)
    obs[0] = True
    obs[1:] = xs[1:] != xs[:-1]
    dense = np.cumsum(obs)
    starts = np.flatnonzero(obs)
    ends = np.empty(len(starts), dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_r = 0.5 * (starts + ends + 1.0)
    ranks[order] = avg_r[dense - 1]
    return ranks


def compute_spearman_within_account(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    account_ids: np.ndarray,
    *,
    min_posts: int = 5,
) -> float:
    """Macro-average within-account Spearman rho (assigns 0.0 on constant predictions)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    codes, _ = pd.factorize(np.asarray(account_ids), sort=False)
    order = np.argsort(codes, kind="mergesort")
    cs, ys, ps = codes[order], y[order], p[order]
    changes = np.flatnonzero(cs[1:] != cs[:-1]) + 1 if len(cs) > 1 else np.empty(0, dtype=np.int64)
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(cs)]))

    rhos: list[float] = []
    for s, e in zip(starts, ends, strict=True):
        n = int(e - s)
        if n < min_posts:
            continue
        gv, gp = ys[s:e], ps[s:e]
        if gp.max() == gp.min() or gv.max() == gv.min():
            rhos.append(0.0)
            continue
        mean_r = 0.5 * (n + 1.0)
        rx = _fast_rank_avg(gp) - mean_r
        ry = _fast_rank_avg(gv) - mean_r
        denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        rho = float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0
        rhos.append(rho if math.isfinite(rho) else 0.0)
    return float(np.mean(rhos)) if rhos else 0.0


def evaluate_predictions(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    *,
    account_ids: np.ndarray | Sequence[Any] | None = None,
    baseline_recent_mean_sre: float | None = None,
    q21: np.ndarray | None = None,
) -> dict[str, Any]:
    """Comprehensive transparent evaluation suite matching Wave 1-4 reporting standards."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return {"n_posts": 0}
    if not np.all(np.isfinite(p)):
        raise ValueError("y_pred contains non-finite values")
    p = np.maximum(p, 0.0)

    denom = np.maximum(y, 10.0)
    e = np.abs(p - y) / denom
    sre = float(np.mean(e))

    pos = y > 0
    raw_mape = float(np.mean(np.abs(p[pos] - y[pos]) / y[pos])) if np.any(pos) else float("nan")
    medape = float(np.median(e))
    sum_y = float(np.sum(y))
    wape = float(np.sum(np.abs(p - y)) / sum_y) if sum_y > 0 else float("nan")

    sm_den = np.abs(p) + np.abs(y)
    smape = float(np.mean(np.where(sm_den > 0, 2.0 * np.abs(p - y) / np.where(sm_den > 0, sm_den, 1.0), 0.0)))

    ly = np.log1p(np.maximum(y, 0.0))
    lp = np.log1p(p)
    log_mae = float(np.mean(np.abs(lp - ly)))
    ly_pos = ly > 1e-6
    log1p_mape = float(np.mean(np.abs(lp[ly_pos] - ly[ly_pos]) / ly[ly_pos])) if np.any(ly_pos) else float("nan")
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    log_r2 = float(1.0 - float(np.sum((lp - ly) ** 2)) / ss_tot) if ss_tot > 0 else 0.0

    # Weighted exceedance balance (theoretical Bayes optimum = 0.5000)
    inv_w = 1.0 / denom
    weighted_exceed = float(np.sum(inv_w * (y > p)) / np.sum(inv_w))

    ratio_2x = np.maximum(p + 1.0, y + 1.0) / np.minimum(p + 1.0, y + 1.0)
    out: dict[str, Any] = {
        "n_posts": int(len(y)),
        "sre": sre,
        "sprout_relative_error": sre,
        "raw_mape": raw_mape,
        "medape": medape,
        "wape": wape,
        "smape": smape,
        "log1p_mape": log1p_mape,
        "log_mae": log_mae,
        "log_r2": log_r2,
        "within_15pct_rate": float(np.mean(e <= 0.15)),
        "within_2x_rate": float(np.mean(ratio_2x <= 2.0)),
        "p90_ape": float(np.quantile(e, 0.90)),
        "p95_ape": float(np.quantile(e, 0.95)),
        "weighted_exceedance_rate": weighted_exceed,
    }
    if account_ids is not None:
        acc_arr = np.asarray(account_ids)
        out["n_accounts"] = int(len(np.unique(acc_arr)))
        out["spearman_u"] = compute_spearman_within_account(y, p, acc_arr, min_posts=5)
    if baseline_recent_mean_sre is not None and sre > 1e-12:
        out["ratio_vs_mean"] = float(baseline_recent_mean_sre / sre)
    if q21 is not None:
        qm = enforce_monotonic_q21(q21, method="accumulate")
        # TAU_21 index 2 is 0.10, index 18 is 0.90
        out["cov80"] = float(np.mean((y >= qm[:, 2]) & (y <= qm[:, 18])))
        err = ly[:, None] - np.log1p(qm)
        out["pinball_log1p"] = float(np.mean(np.maximum(TAU_21[None, :] * err, (TAU_21[None, :] - 1.0) * err)))
    return out
