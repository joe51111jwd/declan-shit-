"""Tree-based distributional model families (Families 1 & 2, strictly `n_jobs=1`).

- `LGBMMMFam` (G1): Direct MM-Majorized smooth Sprout `relativeError` LightGBM in log-view space
  + Bayes-self-consistent calibrated `TAU_21` distribution reconstruction.
- `LGBMAsymFlop` (G3/S1): 5-head Asymmetric Left/Right Semivariance + Explicit Flop-Tail Mixture
  LightGBM with leak-free inner-OOF residual training & Split-{Normal,Laplace}+Flop CDF inversion.
- `XGBMMAsym` (X2): Depthwise XGBoost Direct MM-Majorized Log-MAPE + Asymmetric Flop-Mixture
  with location-aligned `TAU_21` quantiles.
"""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from .math_decoder import (
    TAU_21,
    decode_bayes_q21,
    enforce_monotonic_q21,
    invert_splitnorm_flop_mixture_q21,
    shift_q21_to_match_pred,
    sprout_relative_error,
)

HALF_NORMAL_MEAN: float = 0.5 * math.sqrt(2.0 / math.pi)


# ---------------------------------------------------------------------------
# Exact MM-Majorized Smooth Sprout MAPE Objectives (|grad/hess| <= 1.0!)
# ---------------------------------------------------------------------------

def mm_sprout_lgb_obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
    y = train_data.get_label()
    z = np.clip(preds, -4.0, 18.0)
    p = np.exp(z)
    denom = np.maximum(y, 10.0)
    w = 1.0 / denom
    eps = 0.02 * denom
    diff = p - y
    wp = w * p
    grad = wp * (diff / np.sqrt(diff * diff + eps * eps))
    hess = np.maximum(wp, np.maximum(0.25 * w * y, 1e-2))
    return grad, hess


def sprout_lgb_feval(preds: np.ndarray, eval_data: lgb.Dataset) -> tuple[str, float, bool]:
    y = eval_data.get_label()
    p = np.exp(np.clip(preds, -4.0, 18.0))
    return "sprout_rel_err", float(np.mean(np.abs(p - y) / np.maximum(y, 10.0))), False


def mm_sprout_xgb_obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
    y = dtrain.get_label().astype(np.float64)
    z = np.clip(preds.astype(np.float64), -4.0, 18.0)
    p = np.exp(z)
    denom = np.maximum(y, 10.0)
    w = 1.0 / denom
    eps = 0.02 * denom
    diff = p - y
    wp = w * p
    grad = wp * (diff / np.sqrt(diff * diff + eps * eps))
    hess = np.maximum(wp, np.maximum(0.25 * w * y, 1e-2))
    return grad.astype(np.float32), hess.astype(np.float32)


def sprout_xgb_feval(preds: np.ndarray, dval: xgb.DMatrix) -> tuple[str, float]:
    y = dval.get_label().astype(np.float64)
    p = np.exp(np.clip(preds.astype(np.float64), -4.0, 18.0))
    return "sprout_rel_err", float(np.mean(np.abs(p - y) / np.maximum(y, 10.0)))


def _anchor_to_init_z(log1p_anchor: np.ndarray) -> np.ndarray:
    a = np.maximum(np.expm1(np.clip(np.asarray(log1p_anchor, dtype=np.float64), 0.0, 18.0)), 1.0)
    return np.log(a)


def _tune_splitnorm_flop_params(
    la: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    s_l: np.ndarray,
    s_r: np.ndarray,
    p_f: np.ndarray,
    d_f: np.ndarray,
    *,
    max_rows: int = 2_500,
) -> dict[str, Any]:
    """Coordinate-search Split-{Normal,Laplace} + Flop-Mixture parameters strictly on inner val."""
    n = len(y)
    if n < 30:
        return {"tail_type": "normal", "c_l": 1.0, "c_r": 1.0, "w_flop": 0.0, "sigma_flop": 0.45, "mu_shift": 0.0}
    if n > max_rows:
        idx = np.sort(np.random.default_rng(42).choice(n, size=max_rows, replace=False))
        la, y, mu, s_l, s_r, p_f, d_f = la[idx], y[idx], mu[idx], s_l[idx], s_r[idx], p_f[idx], d_f[idx]

    def _ev(tt: str, cl: float, cr: float, wf: float, sf: float, ms: float) -> float:
        q = invert_splitnorm_flop_mixture_q21(
            la, mu, s_l, s_r, p_f, d_f,
            c_l=cl, c_r=cr, w_flop=wf, sigma_flop=sf, mu_shift=ms, tail_type=tt, n_iter=12,
        )
        return sprout_relative_error(y, decode_bayes_q21(q))

    best = {"tail_type": "normal", "c_l": 1.0, "c_r": 1.0, "w_flop": 0.0, "sigma_flop": 0.45, "mu_shift": 0.0}
    best_s = 9e9
    for tt in ("normal", "laplace"):
        cl_b, cr_b, ms_b = 1.0, 1.0, 0.0
        sb = _ev(tt, cl_b, cr_b, 0.0, 0.45, ms_b)
        for cl in np.linspace(0.65, 1.55, 7):
            s = _ev(tt, float(cl), cr_b, 0.0, 0.45, ms_b)
            if s < sb:
                sb, cl_b = s, float(cl)
        for cr in np.linspace(0.65, 1.55, 7):
            s = _ev(tt, cl_b, float(cr), 0.0, 0.45, ms_b)
            if s < sb:
                sb, cr_b = s, float(cr)
        for ms in np.linspace(-0.14, 0.14, 7):
            s = _ev(tt, cl_b, cr_b, 0.0, 0.45, float(ms))
            if s < sb:
                sb, ms_b = s, float(ms)
        if sb < best_s:
            best_s = sb
            best = {"tail_type": tt, "c_l": cl_b, "c_r": cr_b, "w_flop": 0.0, "sigma_flop": 0.45, "mu_shift": ms_b}

    tt, cl_b, cr_b, ms_b, wf_b, sf_b = (
        best["tail_type"], best["c_l"], best["c_r"], best["mu_shift"], 0.0, 0.45
    )
    sb = best_s
    for wf in (0.25, 0.55, 0.90):
        for mult in (0.85, 1.0):
            cl_t = max(0.45, cl_b * mult)
            s = _ev(tt, cl_t, cr_b, wf, sf_b, ms_b)
            if s < sb:
                sb, wf_b, cl_b = s, wf, cl_t
    for ms in np.linspace(ms_b - 0.08, ms_b + 0.08, 5):
        s = _ev(tt, cl_b, cr_b, wf_b, sf_b, float(ms))
        if s < sb:
            sb, ms_b = s, float(ms)
    return {"tail_type": tt, "c_l": float(cl_b), "c_r": float(cr_b), "w_flop": float(wf_b), "sigma_flop": float(sf_b), "mu_shift": float(ms_b)}


# ---------------------------------------------------------------------------
# Family 1A: LGBMMMFam (G1 — Direct MM-Majorized Log-MAPE LightGBM)
# ---------------------------------------------------------------------------

class LGBMMMFam:
    """Direct MM-Majorized Sprout-MAPE LightGBM with Bayes-consistent `TAU_21` calibration."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)
        self.booster: lgb.Booster | None = None
        self.q_resid_warm: np.ndarray = np.zeros(21, dtype=np.float64)
        self.q_resid_cold: np.ndarray = np.zeros(21, dtype=np.float64)
        self.fitted: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        anc_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        anc_va: np.ndarray,
        scale_va: np.ndarray,
        warm_va: np.ndarray,
    ) -> LGBMMMFam:
        small = len(X_tr) < 10_000
        init_tr = _anchor_to_init_z(anc_tr)
        init_va = _anchor_to_init_z(anc_va)
        params: dict[str, Any] = {
            "objective": mm_sprout_lgb_obj,
            "metric": "None",
            "learning_rate": 0.035 if small else 0.05,
            "num_leaves": 15 if small else 31,
            "max_depth": 4 if small else 6,
            "min_child_samples": 30 if small else 50,
            "min_sum_hessian_in_leaf": 1.0 if small else 2.0,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.40,
            "reg_alpha": 2.0,
            "reg_lambda": 12.0,
            "max_bin": 63,
            "num_threads": 1,
            "verbose": -1,
            "seed": self.seed,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr, free_raw_data=True)
        dva = lgb.Dataset(X_va, label=y_va, init_score=init_va, reference=dtr, free_raw_data=True)
        self.booster = lgb.train(
            params,
            dtr,
            num_boost_round=650,
            valid_sets=[dva],
            feval=sprout_lgb_feval,
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        # Calibrate normalized log residuals strictly on inner validation fold
        z_va = init_va + self.booster.predict(X_va)
        p_va = np.exp(np.clip(z_va, -4.0, 18.0))
        u_va = (np.log1p(np.maximum(y_va, 0.0)) - np.log1p(p_va)) / np.clip(scale_va, 0.25, 2.0)
        g_q = np.quantile(u_va, TAU_21)
        self.q_resid_warm = np.quantile(u_va[warm_va], TAU_21) if int(np.sum(warm_va)) >= 80 else g_q
        self.q_resid_cold = np.quantile(u_va[~warm_va], TAU_21) if int(np.sum(~warm_va)) >= 80 else g_q
        self.fitted = True
        return self

    def predict_q21(self, X: np.ndarray, log1p_anchor: np.ndarray, scale: np.ndarray, is_warm: np.ndarray) -> np.ndarray:
        assert self.booster is not None
        z = _anchor_to_init_z(log1p_anchor) + self.booster.predict(X)
        p = np.exp(np.clip(z, -4.0, 18.0))
        lp = np.log1p(p)
        sc = np.clip(np.asarray(scale, dtype=np.float64), 0.25, 2.0)
        q_tmpl = np.where(np.asarray(is_warm, dtype=bool)[:, None], self.q_resid_warm[None, :], self.q_resid_cold[None, :])
        q_raw = enforce_monotonic_q21(np.expm1(np.clip(lp[:, None] + sc[:, None] * q_tmpl, 0.0, 18.0)), method="accumulate")
        for _ in range(3):
            p_dec = decode_bayes_q21(q_raw)
            q_raw = q_raw * np.clip(p / np.maximum(p_dec, 1e-3), 0.4, 2.5)[:, None]
        return enforce_monotonic_q21(q_raw, method="accumulate")

    def to_state(self) -> dict[str, Any]:
        assert self.booster is not None
        return {
            "booster_str": self.booster.model_to_string(),
            "q_resid_warm": self.q_resid_warm.astype(np.float32),
            "q_resid_cold": self.q_resid_cold.astype(np.float32),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> LGBMMMFam:
        obj = cls()
        obj.booster = lgb.Booster(model_str=state["booster_str"])
        obj.q_resid_warm = np.asarray(state["q_resid_warm"], dtype=np.float64)
        obj.q_resid_cold = np.asarray(state["q_resid_cold"], dtype=np.float64)
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Family 1B: LGBMAsymFlop (G3/S1 — Asymmetric Left/Right + Explicit Flop Mixture)
# ---------------------------------------------------------------------------

class LGBMAsymFlop:
    """5-head Asymmetric Split-{Normal,Laplace} + Explicit Flop-Tail Mixture LightGBM."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)
        self.b_mu: lgb.Booster | None = None
        self.b_sl: lgb.Booster | None = None
        self.b_sr: lgb.Booster | None = None
        self.b_pf: lgb.Booster | None = None
        self.b_df: lgb.Booster | None = None
        self.cal_warm: dict[str, Any] = {}
        self.cal_cold: dict[str, Any] = {}
        self.fitted: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        anc_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        anc_va: np.ndarray,
        warm_va: np.ndarray,
        *,
        groups_tr: np.ndarray | None = None,
    ) -> LGBMAsymFlop:
        small = len(X_tr) < 10_000
        base: dict[str, Any] = {
            "learning_rate": 0.045 if small else 0.055,
            "num_leaves": 15 if small else 31,
            "max_depth": 4 if small else 6,
            "min_child_samples": 30 if small else 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.38,
            "reg_alpha": 1.8,
            "reg_lambda": 12.0,
            "max_bin": 63,
            "num_threads": 1,
            "verbose": -1,
        }
        scale_p = dict(base, num_leaves=11 if small else 23, max_depth=3 if small else 5, reg_lambda=18.0)
        flop_p = dict(base, num_leaves=11 if small else 23, max_depth=3 if small else 5, reg_lambda=18.0)

        ly_tr = np.log1p(np.maximum(y_tr, 0.0))
        ly_va = np.log1p(np.maximum(y_va, 0.0))
        r_tr = ly_tr - anc_tr
        r_va = ly_va - anc_va
        anc_tr_lin = np.maximum(np.expm1(np.clip(anc_tr, 0.0, 18.0)), 1.0)
        anc_va_lin = np.maximum(np.expm1(np.clip(anc_va, 0.0, 18.0)), 1.0)
        y_flop_tr = (y_tr < 0.30 * anc_tr_lin).astype(np.float32)
        y_flop_va = (y_va < 0.30 * anc_va_lin).astype(np.float32)
        d_flop_tr = np.maximum(0.0, anc_tr - ly_tr)
        d_flop_va = np.maximum(0.0, anc_va - ly_va)

        # Leak-free 2-split inner OOF `mu_tr_oof` for Stage-2 residual heads!
        mu_tr_oof = np.zeros(len(X_tr), dtype=np.float64)
        if groups_tr is not None:
            uniq_g = np.unique(groups_tr)
            split_flag = np.isin(groups_tr, uniq_g[::2])
        else:
            split_flag = (np.arange(len(X_tr)) % 2) == 0

        p_mu = dict(base, objective="regression_l1", metric="l1", seed=self.seed)
        for s_idx, m_va_in in enumerate((split_flag, ~split_flag)):
            m_tr_in = ~m_va_in
            if int(np.sum(m_tr_in)) < 40 or int(np.sum(m_va_in)) < 20:
                mu_tr_oof[m_va_in] = float(np.median(r_tr))
                continue
            d1 = lgb.Dataset(X_tr[m_tr_in], label=r_tr[m_tr_in], free_raw_data=True)
            d2 = lgb.Dataset(X_tr[m_va_in], label=r_tr[m_va_in], reference=d1, free_raw_data=True)
            b_in = lgb.train(
                dict(p_mu, seed=self.seed + 13 * s_idx),
                d1,
                num_boost_round=500,
                valid_sets=[d2],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            mu_tr_oof[m_va_in] = b_in.predict(X_tr[m_va_in])

        # Full Head 1 (`mu`) early-stopped on outer-inner validation `X_va`
        dtr = lgb.Dataset(X_tr, label=r_tr, free_raw_data=True)
        dva = lgb.Dataset(X_va, label=r_va, reference=dtr, free_raw_data=True)
        self.b_mu = lgb.train(p_mu, dtr, num_boost_round=600, valid_sets=[dva], callbacks=[lgb.early_stopping(35, verbose=False)])
        mu_va = self.b_mu.predict(X_va)

        # Stage-2 targets strictly from leak-free inner-OOF residuals
        res_tr = r_tr - mu_tr_oof
        res_va = r_va - mu_va
        uL_tr, uR_tr = np.maximum(0.0, -res_tr), np.minimum(np.maximum(0.0, res_tr), 4.5)
        uL_va, uR_va = np.maximum(0.0, -res_va), np.minimum(np.maximum(0.0, res_va), 4.5)

        p_sc = dict(scale_p, objective="huber", alpha=1.5, metric="l1")
        self.b_sl = lgb.train(
            dict(p_sc, seed=self.seed + 1),
            lgb.Dataset(X_tr, label=uL_tr, free_raw_data=True),
            num_boost_round=450,
            valid_sets=[lgb.Dataset(X_va, label=uL_va, free_raw_data=True)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        self.b_sr = lgb.train(
            dict(p_sc, seed=self.seed + 2),
            lgb.Dataset(X_tr, label=uR_tr, free_raw_data=True),
            num_boost_round=450,
            valid_sets=[lgb.Dataset(X_va, label=uR_va, free_raw_data=True)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )

        # Head 4A (`p_flop`) & Head 4B (`d_flop`)
        self.b_pf = lgb.train(
            dict(flop_p, objective="binary", metric="binary_logloss", seed=self.seed + 3),
            lgb.Dataset(X_tr, label=y_flop_tr, free_raw_data=True),
            num_boost_round=450,
            valid_sets=[lgb.Dataset(X_va, label=y_flop_va, free_raw_data=True)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        fm_tr = y_flop_tr > 0.5
        fm_va = y_flop_va > 0.5
        if int(np.sum(fm_tr)) >= 40 and int(np.sum(fm_va)) >= 10:
            self.b_df = lgb.train(
                dict(flop_p, objective="regression_l1", metric="l1", seed=self.seed + 4),
                lgb.Dataset(X_tr[fm_tr], label=d_flop_tr[fm_tr], free_raw_data=True),
                num_boost_round=400,
                valid_sets=[lgb.Dataset(X_va[fm_va], label=d_flop_va[fm_va], free_raw_data=True)],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
        else:
            self.b_df = None

        sL_va = np.clip(self.b_sl.predict(X_va) / HALF_NORMAL_MEAN, 0.08, 3.5)
        sR_va = np.clip(self.b_sr.predict(X_va) / HALF_NORMAL_MEAN, 0.08, 4.0)
        pf_va = np.clip(self.b_pf.predict(X_va), 0.0, 1.0)
        df_va = np.clip(self.b_df.predict(X_va), 0.5, 6.0) if self.b_df is not None else np.full(len(X_va), 1.6)

        self.cal_warm = _tune_splitnorm_flop_params(
            anc_va[warm_va], y_va[warm_va], mu_va[warm_va], sL_va[warm_va], sR_va[warm_va], pf_va[warm_va], df_va[warm_va]
        ) if int(np.sum(warm_va)) >= 40 else _tune_splitnorm_flop_params(anc_va, y_va, mu_va, sL_va, sR_va, pf_va, df_va)
        self.cal_cold = _tune_splitnorm_flop_params(
            anc_va[~warm_va], y_va[~warm_va], mu_va[~warm_va], sL_va[~warm_va], sR_va[~warm_va], pf_va[~warm_va], df_va[~warm_va]
        ) if int(np.sum(~warm_va)) >= 40 else dict(self.cal_warm)
        self.fitted = True
        return self

    def predict_q21(self, X: np.ndarray, log1p_anchor: np.ndarray, is_warm: np.ndarray) -> np.ndarray:
        assert self.b_mu is not None and self.b_sl is not None and self.b_sr is not None and self.b_pf is not None
        mu = self.b_mu.predict(X)
        s_l = np.clip(self.b_sl.predict(X) / HALF_NORMAL_MEAN, 0.08, 3.5)
        s_r = np.clip(self.b_sr.predict(X) / HALF_NORMAL_MEAN, 0.08, 4.0)
        p_f = np.clip(self.b_pf.predict(X), 0.0, 1.0)
        d_f = np.clip(self.b_df.predict(X), 0.5, 6.0) if self.b_df is not None else np.full(len(X), 1.6)

        warm = np.asarray(is_warm, dtype=bool)
        q_out = np.empty((len(X), 21), dtype=np.float64)
        for m, cal in ((warm, self.cal_warm), (~warm, self.cal_cold)):
            if not np.any(m):
                continue
            q_out[m] = invert_splitnorm_flop_mixture_q21(
                log1p_anchor[m], mu[m], s_l[m], s_r[m], p_f[m], d_f[m],
                c_l=cal["c_l"], c_r=cal["c_r"], w_flop=cal["w_flop"],
                sigma_flop=cal["sigma_flop"], mu_shift=cal["mu_shift"],
                tail_type=cal["tail_type"], n_iter=24,
            )
        return enforce_monotonic_q21(q_out, method="accumulate")

    def to_state(self) -> dict[str, Any]:
        assert self.b_mu is not None and self.b_sl is not None and self.b_sr is not None and self.b_pf is not None
        return {
            "b_mu": self.b_mu.model_to_string(),
            "b_sl": self.b_sl.model_to_string(),
            "b_sr": self.b_sr.model_to_string(),
            "b_pf": self.b_pf.model_to_string(),
            "b_df": self.b_df.model_to_string() if self.b_df is not None else None,
            "cal_warm": self.cal_warm,
            "cal_cold": self.cal_cold,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> LGBMAsymFlop:
        obj = cls()
        obj.b_mu = lgb.Booster(model_str=state["b_mu"])
        obj.b_sl = lgb.Booster(model_str=state["b_sl"])
        obj.b_sr = lgb.Booster(model_str=state["b_sr"])
        obj.b_pf = lgb.Booster(model_str=state["b_pf"])
        obj.b_df = lgb.Booster(model_str=state["b_df"]) if state.get("b_df") else None
        obj.cal_warm = dict(state["cal_warm"])
        obj.cal_cold = dict(state["cal_cold"])
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Family 2: XGBMMAsym (X2 — Depthwise XGBoost MM-MAPE + Asymmetric Flop-Mixture)
# ---------------------------------------------------------------------------

class XGBMMAsym:
    """Depthwise XGBoost Direct MM-Majorized Log-MAPE + Asymmetric Flop-Mixture."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)
        self.b_mm: xgb.Booster | None = None
        self.b_mu: xgb.Booster | None = None
        self.b_sl: xgb.Booster | None = None
        self.b_sr: xgb.Booster | None = None
        self.b_pf: xgb.Booster | None = None
        self.cal_warm: dict[str, Any] = {}
        self.cal_cold: dict[str, Any] = {}
        self.mm_blend_warm: float = 0.50
        self.mm_blend_cold: float = 0.50
        self.fitted: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        anc_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        anc_va: np.ndarray,
        warm_va: np.ndarray,
        *,
        groups_tr: np.ndarray | None = None,
    ) -> XGBMMAsym:
        small = len(X_tr) < 10_000
        common: dict[str, Any] = {
            "tree_method": "hist",
            "grow_policy": "depthwise",
            "subsample": 0.80,
            "colsample_bylevel": 0.70,
            "max_bin": 64,
            "nthread": 1,
            "verbosity": 0,
            "seed": self.seed,
        }
        p_mm = dict(
            common,
            max_depth=4 if small else 5,
            learning_rate=0.045 if small else 0.06,
            min_child_weight=20.0 if small else 35.0,
            colsample_bytree=0.50,
            reg_alpha=2.5,
            reg_lambda=15.0,
            gamma=0.06,
            base_score=0.0,
            disable_default_eval_metric=1,
        )
        p_mu = dict(
            common,
            objective="reg:absoluteerror",
            eval_metric="mae",
            max_depth=4 if small else 5,
            learning_rate=0.05 if small else 0.065,
            min_child_weight=25.0 if small else 40.0,
            colsample_bytree=0.50,
            reg_alpha=2.0,
            reg_lambda=15.0,
            gamma=0.05,
        )
        p_sc = dict(
            common,
            objective="reg:pseudohubererror",
            huber_slope=1.5,
            eval_metric="mae",
            max_depth=3 if small else 4,
            learning_rate=0.06,
            min_child_weight=35.0 if small else 55.0,
            colsample_bytree=0.45,
            reg_alpha=2.5,
            reg_lambda=20.0,
            gamma=0.06,
        )
        p_pf = dict(
            common,
            objective="binary:logistic",
            eval_metric="logloss",
            max_depth=3 if small else 4,
            learning_rate=0.06,
            min_child_weight=30.0 if small else 50.0,
            colsample_bytree=0.45,
            reg_alpha=2.5,
            reg_lambda=18.0,
            gamma=0.06,
        )

        # 1. Direct MM-MAPE head
        init_tr = _anchor_to_init_z(anc_tr)
        init_va = _anchor_to_init_z(anc_va)
        dtr_mm = xgb.DMatrix(X_tr, label=y_tr)
        dtr_mm.set_base_margin(init_tr)
        dva_mm = xgb.DMatrix(X_va, label=y_va)
        dva_mm.set_base_margin(init_va)
        self.b_mm = xgb.train(
            p_mm, dtr_mm, num_boost_round=380, obj=mm_sprout_xgb_obj, custom_metric=sprout_xgb_feval,
            evals=[(dva_mm, "val")], early_stopping_rounds=25, verbose_eval=False,
        )
        p_mm_va = np.exp(np.clip(self.b_mm.predict(dva_mm), -4.0, 18.0))

        # 2. Distributional heads with leak-free 2-split inner OOF residuals
        ly_tr = np.log1p(np.maximum(y_tr, 0.0))
        ly_va = np.log1p(np.maximum(y_va, 0.0))
        r_tr, r_va = ly_tr - anc_tr, ly_va - anc_va
        anc_tr_lin = np.maximum(np.expm1(np.clip(anc_tr, 0.0, 18.0)), 1.0)
        anc_va_lin = np.maximum(np.expm1(np.clip(anc_va, 0.0, 18.0)), 1.0)
        yf_tr = (y_tr < 0.30 * anc_tr_lin).astype(np.float32)
        yf_va = (y_va < 0.30 * anc_va_lin).astype(np.float32)

        mu_tr_oof = np.zeros(len(X_tr), dtype=np.float64)
        if groups_tr is not None:
            ug = np.unique(groups_tr)
            sp_flag = np.isin(groups_tr, ug[::2])
        else:
            sp_flag = (np.arange(len(X_tr)) % 2) == 0
        for s_i, m_in_va in enumerate((sp_flag, ~sp_flag)):
            m_in_tr = ~m_in_va
            if int(np.sum(m_in_tr)) < 40 or int(np.sum(m_in_va)) < 20:
                mu_tr_oof[m_in_va] = float(np.median(r_tr))
                continue
            b_in = xgb.train(
                dict(p_mu, seed=self.seed + 11 * s_i),
                xgb.DMatrix(X_tr[m_in_tr], label=r_tr[m_in_tr]),
                num_boost_round=280,
                evals=[(xgb.DMatrix(X_tr[m_in_va], label=r_tr[m_in_va]), "val")],
                early_stopping_rounds=20,
                verbose_eval=False,
            )
            mu_tr_oof[m_in_va] = b_in.predict(xgb.DMatrix(X_tr[m_in_va]))

        dtr_r = xgb.DMatrix(X_tr, label=r_tr)
        dva_r = xgb.DMatrix(X_va, label=r_va)
        self.b_mu = xgb.train(p_mu, dtr_r, num_boost_round=350, evals=[(dva_r, "val")], early_stopping_rounds=25, verbose_eval=False)
        mu_va = self.b_mu.predict(dva_r)

        res_tr, res_va = r_tr - mu_tr_oof, r_va - mu_va
        uL_tr, uR_tr = np.maximum(0.0, -res_tr), np.minimum(np.maximum(0.0, res_tr), 4.5)
        uL_va, uR_va = np.maximum(0.0, -res_va), np.minimum(np.maximum(0.0, res_va), 4.5)

        self.b_sl = xgb.train(
            dict(p_sc, seed=self.seed + 1), xgb.DMatrix(X_tr, label=uL_tr), num_boost_round=280,
            evals=[(xgb.DMatrix(X_va, label=uL_va), "val")], early_stopping_rounds=20, verbose_eval=False,
        )
        self.b_sr = xgb.train(
            dict(p_sc, seed=self.seed + 2), xgb.DMatrix(X_tr, label=uR_tr), num_boost_round=280,
            evals=[(xgb.DMatrix(X_va, label=uR_va), "val")], early_stopping_rounds=20, verbose_eval=False,
        )
        self.b_pf = xgb.train(
            dict(p_pf, seed=self.seed + 3), xgb.DMatrix(X_tr, label=yf_tr), num_boost_round=280,
            evals=[(xgb.DMatrix(X_va, label=yf_va), "val")], early_stopping_rounds=20, verbose_eval=False,
        )

        dva_x = xgb.DMatrix(X_va)
        sL_va = np.clip(self.b_sl.predict(dva_x) / HALF_NORMAL_MEAN, 0.08, 3.5)
        sR_va = np.clip(self.b_sr.predict(dva_x) / HALF_NORMAL_MEAN, 0.08, 4.0)
        pf_va = np.clip(self.b_pf.predict(dva_x), 0.0, 1.0)
        df_va = np.full(len(X_va), 1.65, dtype=np.float64)

        self.cal_warm = _tune_splitnorm_flop_params(
            anc_va[warm_va], y_va[warm_va], mu_va[warm_va], sL_va[warm_va], sR_va[warm_va], pf_va[warm_va], df_va[warm_va]
        ) if int(np.sum(warm_va)) >= 40 else _tune_splitnorm_flop_params(anc_va, y_va, mu_va, sL_va, sR_va, pf_va, df_va)
        self.cal_cold = _tune_splitnorm_flop_params(
            anc_va[~warm_va], y_va[~warm_va], mu_va[~warm_va], sL_va[~warm_va], sR_va[~warm_va], pf_va[~warm_va], df_va[~warm_va]
        ) if int(np.sum(~warm_va)) >= 40 else dict(self.cal_warm)

        # Tune geometric blend weight between MM head & Bayes-decoded mixture strictly on val
        def _tune_blend(mask: np.ndarray, cal: dict[str, Any]) -> float:
            if int(np.sum(mask)) < 25:
                return 0.50
            q_d = invert_splitnorm_flop_mixture_q21(
                anc_va[mask], mu_va[mask], sL_va[mask], sR_va[mask], pf_va[mask], df_va[mask],
                c_l=cal["c_l"], c_r=cal["c_r"], w_flop=cal["w_flop"],
                sigma_flop=cal["sigma_flop"], mu_shift=cal["mu_shift"], tail_type=cal["tail_type"], n_iter=20,
            )
            p_d = decode_bayes_q21(q_d)
            p_m = p_mm_va[mask]
            best_a, best_e = 0.5, 9e9
            for a in (0.0, 0.25, 0.50, 0.75, 1.0):
                p_b = np.expm1(a * np.log1p(p_m) + (1.0 - a) * np.log1p(p_d))
                e = sprout_relative_error(y_va[mask], p_b)
                if e < best_e:
                    best_e, best_a = e, a
            return best_a

        self.mm_blend_warm = _tune_blend(warm_va, self.cal_warm)
        self.mm_blend_cold = _tune_blend(~warm_va, self.cal_cold)
        self.fitted = True
        return self

    def predict_q21(self, X: np.ndarray, log1p_anchor: np.ndarray, is_warm: np.ndarray) -> np.ndarray:
        assert self.b_mm is not None and self.b_mu is not None and self.b_sl is not None and self.b_sr is not None and self.b_pf is not None
        dm = xgb.DMatrix(X)
        dm_mm = xgb.DMatrix(X)
        dm_mm.set_base_margin(_anchor_to_init_z(log1p_anchor))

        p_mm = np.exp(np.clip(self.b_mm.predict(dm_mm), -4.0, 18.0))
        mu = self.b_mu.predict(dm)
        s_l = np.clip(self.b_sl.predict(dm) / HALF_NORMAL_MEAN, 0.08, 3.5)
        s_r = np.clip(self.b_sr.predict(dm) / HALF_NORMAL_MEAN, 0.08, 4.0)
        p_f = np.clip(self.b_pf.predict(dm), 0.0, 1.0)
        d_f = np.full(len(X), 1.65, dtype=np.float64)

        warm = np.asarray(is_warm, dtype=bool)
        q_out = np.empty((len(X), 21), dtype=np.float64)
        for m, cal, alpha in ((warm, self.cal_warm, self.mm_blend_warm), (~warm, self.cal_cold, self.mm_blend_cold)):
            if not np.any(m):
                continue
            q_d = invert_splitnorm_flop_mixture_q21(
                log1p_anchor[m], mu[m], s_l[m], s_r[m], p_f[m], d_f[m],
                c_l=cal["c_l"], c_r=cal["c_r"], w_flop=cal["w_flop"],
                sigma_flop=cal["sigma_flop"], mu_shift=cal["mu_shift"],
                tail_type=cal["tail_type"], n_iter=22,
            )
            if alpha > 1e-6:
                p_d = decode_bayes_q21(q_d)
                p_tgt = np.expm1(alpha * np.log1p(p_mm[m]) + (1.0 - alpha) * np.log1p(p_d))
                q_d = shift_q21_to_match_pred(q_d, p_tgt, n_iter=14)
            q_out[m] = q_d
        return enforce_monotonic_q21(q_out, method="accumulate")

    def to_state(self) -> dict[str, Any]:
        assert self.b_mm is not None and self.b_mu is not None and self.b_sl is not None and self.b_sr is not None and self.b_pf is not None
        return {
            "b_mm": bytes(self.b_mm.save_raw(raw_format="ubj")),
            "b_mu": bytes(self.b_mu.save_raw(raw_format="ubj")),
            "b_sl": bytes(self.b_sl.save_raw(raw_format="ubj")),
            "b_sr": bytes(self.b_sr.save_raw(raw_format="ubj")),
            "b_pf": bytes(self.b_pf.save_raw(raw_format="ubj")),
            "cal_warm": self.cal_warm,
            "cal_cold": self.cal_cold,
            "mm_blend_warm": self.mm_blend_warm,
            "mm_blend_cold": self.mm_blend_cold,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> XGBMMAsym:
        def _load_ubj(raw: bytes) -> xgb.Booster:
            b = xgb.Booster({"nthread": 1})
            b.load_model(bytearray(raw))
            return b

        obj = cls()
        obj.b_mm = _load_ubj(state["b_mm"])
        obj.b_mu = _load_ubj(state["b_mu"])
        obj.b_sl = _load_ubj(state["b_sl"])
        obj.b_sr = _load_ubj(state["b_sr"])
        obj.b_pf = _load_ubj(state["b_pf"])
        obj.cal_warm = dict(state["cal_warm"])
        obj.cal_cold = dict(state["cal_cold"])
        obj.mm_blend_warm = float(state["mm_blend_warm"])
        obj.mm_blend_cold = float(state["mm_blend_cold"])
        obj.fitted = True
        return obj
