"""Family 3 (`CopulaTTA`): Within-Account Blom Ranker + Empirical-Bayes Recency-Weighted
Account CDF + Gaussian Copula + `< 0.4 ms` Closed-Form Online Per-Account Bayesian MAP Ridge TTA.

Provides genuine architectural diversity orthogonal to pure GBDTs & MLPs:
1. Scale-free within-account LightGBM ranker (`s_theta`) predicts within-account Blom normal
   scores using ONLY content, format, timing, FWL, and NLP features (zero account-scale features).
2. Recency-weighted empirical account CDF (`14d-HL` exponential decay on strictly settled posts
   `t_j <= t_i - 48h`) smoothly shrunk toward the training-fold within-account heavy-tail shape.
3. Gaussian Copula conditions the non-parametric account CDF on `s_theta`.
4. Online closed-form per-account Bayesian MAP Ridge TTA solves a `D x D` (`D ~ 14`) linear
   system strictly on settled history (`< 0.4 ms`), learning per-account feature preferences
   (e.g., whether THIS account's links or videos outperform) plus Bayesian epistemic leverage!
5. Pools Copula & TTA distributions onto canonical `TAU_21` via exact `pool_lop_batch`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import ndtri

from .features import SETTLEMENT_GAP_SECONDS, compute_causal_bounds
from .math_decoder import (
    TAU_21,
    enforce_monotonic_q21,
    pool_lop_batch,
    sprout_relative_error,
)
from .schemas import PredictionRequest, parse_epoch

Z_TAU_21: np.ndarray = ndtri(TAU_21)
P_GRID_25: np.ndarray = np.array(
    [
        0.005, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50,
        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995,
    ],
    dtype=np.float64,
)
Z_GRID_27: np.ndarray = ndtri(P_GRID_25)
LN2: float = math.log(2.0)

SCALE_FREE_PREFIXES: tuple[str, ...] = (
    "clean_chars", "raw_chars", "log1p_clean_chars", "word_count", "avg_word_len",
    "is_short", "is_med", "is_note", "newline_", "first_line_", "has_numbers",
    "caps_ratio", "excl_count", "has_real_question", "emoji_", "quote_char_", "has_list_",
    "starts_with_", "mid_mention_", "lang_mismatch", "is_nonprose", "is_lang_",
    "link_count", "has_external_link", "hashtag_count", "mention_count", "has_grok",
    "bait_", "media_", "has_media", "photo_", "video_", "gif_", "is_photo", "is_multi_photo",
    "is_video", "is_gif", "post_type_", "is_original", "is_quote", "is_reply", "is_root",
    "is_self_reply", "author_thread_pos", "log1p_author_thread_pos", "is_thread_cont",
    "conv_age", "log1p_conv_age", "is_fast_reply", "is_late_reply", "parent_",
    "log1p_parent_", "is_blue_x_", "log1p_dt_prev", "is_burst_", "k_any_", "k_orig_",
    "k_same_", "x_diversity_mult", "cadence_ratio", "hour_", "dow_", "is_weekend",
    "fwl_delta_", "nlp_", "starts_at_x_root", "w4_fmt_link_log_ratio", "w4_fmt_media_log_ratio",
)

TTA_BASIS_CANDIDATES: tuple[str, ...] = (
    "fwl_delta_clean_chars",
    "is_short_lt50",
    "is_note_tweet_gt280",
    "has_real_question",
    "has_media",
    "is_video",
    "link_count",
    "starts_with_at",
    "is_root",
    "log1p_author_thread_pos",
    "is_reply",
    "is_quote",
    "is_burst_5m",
    "x_diversity_mult",
    "nlp_mv_fe_resid_fwl",
    "nlp_mv_p_flop",
    "nlp_sar_sim_top_minus_bot",
    "nlp_sar_knn_pred_resid",
)


def _compute_blom_targets(views: np.ndarray, account_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-account Blom normal scores & sample weights (strictly within training folds)."""
    n = len(views)
    ly = np.log1p(np.maximum(np.asarray(views, dtype=np.float64), 0.0))
    codes, _ = pd.factorize(account_ids, sort=False)
    order = np.argsort(codes, kind="mergesort")
    c_s = codes[order]
    ly_s = ly[order]
    changes = np.flatnonzero(c_s[1:] != c_s[:-1]) + 1 if n > 1 else np.empty(0, dtype=np.int64)
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))

    z_out = np.zeros(n, dtype=np.float64)
    w_out = np.zeros(n, dtype=np.float64)
    for s, e in zip(starts, ends, strict=True):
        m = int(e - s)
        if m < 2:
            continue
        vals = ly_s[s:e]
        ranks = pd.Series(vals).rank(method="average").to_numpy(dtype=np.float64)
        p = np.clip((ranks - 0.375) / (m + 0.25), 1e-4, 1.0 - 1e-4)
        z_out[order[s:e]] = ndtri(p)
        w_out[order[s:e]] = 1.0 / math.sqrt(m / 10.0 + 1.0)
    return z_out, w_out


def _weighted_log_quantile_curve(log_vals: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Compute `(med_u, centered_delta_curve_27, n_eff)` from settled `log1p(views)` & weights."""
    m = len(log_vals)
    if m == 0:
        return float("nan"), np.zeros(len(Z_GRID_27), dtype=np.float64), 0.0
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float(np.median(log_vals)), np.zeros(len(Z_GRID_27), dtype=np.float64), 0.0
    n_eff = (w_sum * w_sum) / max(float(np.sum(weights * weights)), 1e-30)
    if m == 1:
        return float(log_vals[0]), np.zeros(len(Z_GRID_27), dtype=np.float64), 1.0

    order = np.argsort(log_vals, kind="mergesort")
    vs = log_vals[order]
    ws = weights[order]
    p_mid = np.clip((np.cumsum(ws) - 0.5 * ws) / w_sum, 1e-4, 1.0 - 1e-4)
    z_emp = ndtri(p_mid)
    q_curve = np.interp(Z_GRID_27, z_emp, vs)
    med_u = float(q_curve[13])
    delta = np.maximum.accumulate(q_curve - med_u)
    delta -= delta[13]
    return med_u, delta, n_eff


def _solve_online_tta_ridge(
    phi_hist: np.ndarray,
    ly_hist: np.ndarray,
    views_hist: np.ndarray,
    age_days_hist: np.ndarray,
    phi_target: np.ndarray,
    *,
    lam_int: float = 1.5,
    lam_slope: float = 4.0,
    lam_feat: float = 28.0,
) -> tuple[float, float]:
    """Closed-form online Bayesian MAP Ridge TTA (`< 0.35 ms` for `D <= 20`, `M <= 60`).

    Returns `(mu_tta, v_epist)`.
    """
    d = len(phi_target)
    theta0 = np.zeros(d, dtype=np.float64)
    theta0[1] = 1.0
    if len(ly_hist) < 2:
        return float(np.dot(phi_target, theta0)), 1.0

    lam = np.full(d, lam_feat, dtype=np.float64)
    lam[0] = lam_int
    lam[1] = lam_slope

    w_rec = np.exp(-(LN2 / 14.0) * np.maximum(age_days_hist, 0.0))
    w_imp = 1.0 / np.sqrt(np.maximum(views_hist, 10.0))
    w = w_rec * w_imp
    w_mean = float(np.mean(w))
    if w_mean > 1e-12:
        w = w / w_mean

    pw = phi_hist * w[:, None]
    A = pw.T @ phi_hist + np.diag(lam)
    b = pw.T @ ly_hist + lam * theta0
    try:
        theta = np.linalg.solve(A, b)
        v_ep = float(phi_target @ np.linalg.solve(A, phi_target))
    except np.linalg.LinAlgError:
        theta = theta0
        v_ep = 1.0

    mu_tta = float(np.clip(np.dot(phi_target, theta), 0.0, 16.5))
    return mu_tta, max(0.0, min(v_ep, 5.0))


class CopulaTTA:
    """Family 3: Within-account Blom ranker + Gaussian Copula + Online Bayesian MAP Ridge TTA."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = int(seed)
        self.sf_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.tta_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self.tta_medians: np.ndarray = np.empty(0, dtype=np.float64)
        self.tta_scales: np.ndarray = np.ones(0, dtype=np.float64)

        self.ranker: lgb.Booster | None = None
        self.s_mean: float = 0.0
        self.s_std: float = 1.0
        self.delta_within_prior: np.ndarray = 0.80 * Z_GRID_27
        self.sigma_w_prior: float = 0.80
        self.rho: float = 0.35
        self.gamma: float = 1.0
        self.shift: float = 0.0
        self.w_copula: float = 0.60
        self.fitted: bool = False

    def _build_phi(self, X: np.ndarray, s_raw: np.ndarray) -> np.ndarray:
        n = len(s_raw)
        p = len(self.tta_indices)
        phi = np.empty((n, 2 + p), dtype=np.float64)
        phi[:, 0] = 1.0
        phi[:, 1] = np.clip((s_raw - self.s_mean) / max(self.s_std, 1e-3), -4.0, 4.0)
        if p > 0:
            sub = X[:, self.tta_indices].astype(np.float64)
            sub = np.where(np.isfinite(sub), sub, self.tta_medians[None, :])
            phi[:, 2:] = np.clip((sub - self.tta_medians[None, :]) / self.tta_scales[None, :], -4.0, 4.0)
        return phi

    def fit(
        self,
        X_tr: np.ndarray,
        feature_names: Sequence[str],
        posts_tr: pd.DataFrame,
        anc_tr: np.ndarray,
        X_va: np.ndarray,
        posts_va: pd.DataFrame,
        anc_va: np.ndarray,
    ) -> CopulaTTA:
        """Fit scale-free ranker, within-account shape prior, and Copula/TTA fusion on train/val."""
        col_to_idx = {c: i for i, c in enumerate(feature_names)}
        sf_list = [i for i, c in enumerate(feature_names) if c.startswith(SCALE_FREE_PREFIXES)]
        if not sf_list:
            sf_list = list(range(X_tr.shape[1]))
        self.sf_indices = np.asarray(sf_list, dtype=np.int32)

        tta_cols = []
        for c in TTA_BASIS_CANDIDATES:
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            fin = X_tr[:, idx][np.isfinite(X_tr[:, idx])]
            if len(fin) >= 20 and float(np.std(fin)) > 1e-6:
                tta_cols.append(idx)
        self.tta_indices = np.asarray(tta_cols, dtype=np.int32)
        if len(self.tta_indices) > 0:
            sub = X_tr[:, self.tta_indices].astype(np.float64)
            self.tta_medians = np.nanmedian(sub, axis=0)
            stds = np.nanstd(sub, axis=0)
            self.tta_scales = np.where(np.isfinite(stds) & (stds > 0.1), stds, 1.0)
        else:
            self.tta_medians = np.empty(0, dtype=np.float64)
            self.tta_scales = np.empty(0, dtype=np.float64)

        y_tr = posts_tr["views"].to_numpy(dtype=np.float64)
        acc_tr = posts_tr["account_id"].to_numpy()
        y_va = posts_va["views"].to_numpy(dtype=np.float64)
        acc_va = posts_va["account_id"].to_numpy()

        # Estimate empirical within-account heavy-tail shape strictly on training accounts
        ly_tr = np.log1p(np.maximum(y_tr, 0.0))
        codes, _ = pd.factorize(acc_tr, sort=False)
        order = np.argsort(codes, kind="mergesort")
        c_s, ly_s = codes[order], ly_tr[order]
        ch = np.flatnonzero(c_s[1:] != c_s[:-1]) + 1 if len(c_s) > 1 else np.empty(0, dtype=np.int64)
        d_sum = np.zeros(len(Z_GRID_27), dtype=np.float64)
        d_wt = 0.0
        v_list = []
        for s, e in zip(np.concatenate(([0], ch)), np.concatenate((ch, [len(c_s)])), strict=True):
            m = int(e - s)
            if m >= 4:
                vals = ly_s[s:e]
                qs = np.quantile(vals, P_GRID_25)
                w_a = float(min(m, 30))
                d_sum += w_a * (qs - qs[13])
                d_wt += w_a
                v_list.append(float(np.var(vals, ddof=1)))
        if d_wt > 0.0:
            dw = np.maximum.accumulate(d_sum / d_wt)
            self.delta_within_prior = dw - dw[13]
            self.sigma_w_prior = float(np.clip(math.sqrt(float(np.median(v_list))), 0.35, 1.8))

        # Fit scale-free within-account Blom ranker
        z_tr, w_tr = _compute_blom_targets(y_tr, acc_tr)
        z_va, w_va = _compute_blom_targets(y_va, acc_va)
        dtrain = lgb.Dataset(X_tr[:, self.sf_indices], label=z_tr, weight=w_tr, free_raw_data=True)
        dval = lgb.Dataset(X_va[:, self.sf_indices], label=z_va, weight=w_va, reference=dtrain, free_raw_data=True)
        small = len(X_tr) < 12_000
        params = {
            "objective": "huber",
            "alpha": 1.2,
            "metric": "huber",
            "learning_rate": 0.04 if small else 0.055,
            "num_leaves": 15 if small else 31,
            "max_depth": 4 if small else 6,
            "min_child_samples": 25 if small else 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.45,
            "reg_alpha": 2.0,
            "reg_lambda": 12.0,
            "num_threads": 1,
            "verbose": -1,
            "seed": self.seed,
        }
        self.ranker = lgb.train(
            params,
            dtrain,
            num_boost_round=450,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        s_tr = self.ranker.predict(X_tr[:, self.sf_indices])
        self.s_mean = float(np.mean(s_tr))
        self.s_std = max(float(np.std(s_tr)), 0.05)

        # Tune Copula `(rho, gamma, shift, w_copula)` strictly on inner validation split (single pass!)
        s_va = self.ranker.predict(X_va[:, self.sf_indices])
        lq_curves, s_tilde, _ = self._compute_copula_inputs_batch(posts_va, anc_va, s_va)
        q_tta_va = self._compute_tta_q21_batch(X_va, posts_va, anc_va, s_va, s_tilde)
        best_sre = float("inf")
        best_cfg = (0.35, 1.0, 0.0, 0.60)
        for rho in (0.15, 0.30, 0.45, 0.60):
            for gam in (0.85, 1.00, 1.15):
                for sh in (-0.10, 0.0, 0.10):
                    qc = self._eval_copula(lq_curves, s_tilde, rho, gam, sh)
                    for wc in (0.35, 0.55, 0.75, 1.0):
                        p_mix, _ = pool_lop_batch([qc, q_tta_va], [wc, 1.0 - wc], return_q21=False)
                        sre = sprout_relative_error(y_va, p_mix)
                        if sre < best_sre:
                            best_sre = sre
                            best_cfg = (rho, gam, sh, wc)

        self.rho, self.gamma, self.shift, self.w_copula = best_cfg
        self.fitted = True
        return self

    @staticmethod
    def _eval_copula(log_q_curves: np.ndarray, s_tilde: np.ndarray, rho: float, gamma: float, shift: float) -> np.ndarray:
        """Gaussian Copula conditional `TAU_21` quantiles from per-row `(N, 27)` account log-CDFs."""
        n = len(s_tilde)
        scale_r = math.sqrt(max(1.0 - rho * rho, 1e-4)) * gamma
        z_cond = rho * s_tilde[:, None] + scale_r * Z_TAU_21[None, :]
        z_cond = np.clip(z_cond, Z_GRID_27[0], Z_GRID_27[-1])

        # Fast vectorized interpolation along Z_GRID_27
        idx_hi = np.clip(np.searchsorted(Z_GRID_27, z_cond, side="right"), 1, len(Z_GRID_27) - 1)
        idx_lo = idx_hi - 1
        rows = np.arange(n)[:, None]
        z_lo = Z_GRID_27[idx_lo]
        z_hi = Z_GRID_27[idx_hi]
        frac = (z_cond - z_lo) / np.maximum(z_hi - z_lo, 1e-9)
        lq = log_q_curves[rows, idx_lo] + frac * (log_q_curves[rows, idx_hi] - log_q_curves[rows, idx_lo]) + shift
        return enforce_monotonic_q21(np.expm1(np.clip(lq, 0.0, 16.5)), method="accumulate")

    def _compute_copula_inputs_batch(
        self, posts_df: pd.DataFrame, log1p_anchor: np.ndarray, s_raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build causal recency-weighted account `(N, 27)` log-CDFs & standardized ranker scores."""
        n = len(posts_df)
        acct_start, settled_end, strict_prior_end = compute_causal_bounds(posts_df)
        ts = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
        views = pd.to_numeric(posts_df["views"], errors="coerce").to_numpy(dtype=np.float64)

        lq_curves = np.empty((n, len(Z_GRID_27)), dtype=np.float64)
        s_tilde = np.empty(n, dtype=np.float64)
        n_eff_arr = np.empty(n, dtype=np.float64)

        for i in range(n):
            s = int(acct_start[i])
            se = int(settled_end[i])
            pe = int(strict_prior_end[i])
            # Strictly prior score standardization (ZERO outcomes, ZERO future!)
            n_pr = pe - s
            if n_pr >= 3:
                ps = s_raw[s:pe]
                m_u = (n_pr * float(np.mean(ps)) + 3.0 * self.s_mean) / (n_pr + 3.0)
                sd_u = math.sqrt((n_pr * float(np.var(ps)) + 4.0 * self.s_std * self.s_std) / (n_pr + 4.0))
            else:
                m_u, sd_u = self.s_mean, self.s_std
            s_tilde[i] = float(np.clip((s_raw[i] - m_u) / max(sd_u, 0.05), -3.5, 3.5))

            # Strictly settled recency-weighted empirical account CDF
            n_s = se - s
            if n_s >= 1:
                st_s = max(s, se - 60)
                v_s = views[st_s:se]
                t_s = ts[st_s:se]
                valid = np.isfinite(v_s) & (v_s >= 0.0)
                if np.any(valid):
                    lv = np.log1p(v_s[valid])
                    w = np.exp(-(LN2 / 14.0) * np.maximum((ts[i] - t_s[valid]) / 86400.0, 0.0))
                    med_u, delta_u, n_eff = _weighted_log_quantile_curve(lv, w)
                else:
                    med_u, delta_u, n_eff = float(log1p_anchor[i]), self.delta_within_prior, 0.0
            else:
                med_u, delta_u, n_eff = float(log1p_anchor[i]), self.delta_within_prior, 0.0

            # Smooth Empirical-Bayes blend of empirical account shape toward population within-account shape
            w_loc = n_eff / (n_eff + 3.0)
            loc = w_loc * med_u + (1.0 - w_loc) * float(log1p_anchor[i]) if math.isfinite(med_u) else float(log1p_anchor[i])
            w_shp = n_eff / (n_eff + 8.0)
            delta = w_shp * delta_u + (1.0 - w_shp) * self.delta_within_prior
            # Account for small-sample location uncertainty
            infl = math.sqrt(1.0 + 1.0 / (n_eff + 2.0))
            lq_curves[i] = np.maximum(0.0, loc + infl * delta)
            n_eff_arr[i] = n_eff

        return lq_curves, s_tilde, n_eff_arr

    def _compute_tta_q21_batch(
        self,
        X: np.ndarray,
        posts_df: pd.DataFrame,
        log1p_anchor: np.ndarray,
        s_raw: np.ndarray,
        s_tilde: np.ndarray,
    ) -> np.ndarray:
        phi_all = self._build_phi(X, s_raw)
        acct_start, settled_end, _ = compute_causal_bounds(posts_df)
        ts = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
        views = pd.to_numeric(posts_df["views"], errors="coerce").to_numpy(dtype=np.float64)
        n = len(posts_df)
        q_tta = np.empty((n, 21), dtype=np.float64)

        for i in range(n):
            s = int(acct_start[i])
            se = int(settled_end[i])
            st_s = max(s, se - 60)
            v_h = views[st_s:se]
            valid = np.isfinite(v_h) & (v_h >= 0.0)
            if int(np.sum(valid)) >= 2:
                idx_h = np.arange(st_s, se)[valid]
                mu_tta, v_ep = _solve_online_tta_ridge(
                    phi_all[idx_h],
                    np.log1p(views[idx_h]),
                    views[idx_h],
                    (ts[i] - ts[idx_h]) / 86400.0,
                    phi_all[i],
                )
                sig = self.sigma_w_prior * math.sqrt(1.0 + 0.15 * v_ep)
            else:
                mu_tta = float(log1p_anchor[i]) + 0.25 * float(s_tilde[i])
                sig = self.sigma_w_prior * 1.15
            q_tta[i] = np.maximum(0.0, np.expm1(np.clip(mu_tta + sig * Z_TAU_21, 0.0, 16.5)))
        return enforce_monotonic_q21(q_tta, method="accumulate")

    def _predict_components_batch(
        self,
        X: np.ndarray,
        posts_df: pd.DataFrame,
        log1p_anchor: np.ndarray,
        *,
        rho: float,
        gamma: float,
        shift: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.ranker is not None
        s_raw = self.ranker.predict(X[:, self.sf_indices])
        lq_curves, s_tilde, _ = self._compute_copula_inputs_batch(posts_df, log1p_anchor, s_raw)
        q_cop = self._eval_copula(lq_curves, s_tilde, rho, gamma, shift)
        q_tta = self._compute_tta_q21_batch(X, posts_df, log1p_anchor, s_raw, s_tilde)
        return q_cop, q_tta

    def predict_q21_batch(self, X: np.ndarray, posts_df: pd.DataFrame, log1p_anchor: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("CopulaTTA is not fitted.")
        q_cop, q_tta = self._predict_components_batch(
            X, posts_df, log1p_anchor, rho=self.rho, gamma=self.gamma, shift=self.shift
        )
        _, q_pool = pool_lop_batch([q_cop, q_tta], [self.w_copula, 1.0 - self.w_copula], return_q21=True)
        assert q_pool is not None
        return q_pool

    def predict_q21_single(
        self,
        x_row: np.ndarray,
        log1p_anchor: float,
        req: PredictionRequest,
        *,
        hist_rows_settled: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ultra-fast single-post Copula + Online TTA prediction (`< 1.5 ms`)."""
        if not self.fitted or self.ranker is None:
            raise RuntimeError("CopulaTTA is not fitted.")

        s_raw = float(self.ranker.predict(x_row[None, self.sf_indices])[0])
        s_tilde = float(np.clip((s_raw - self.s_mean) / max(self.s_std, 0.05), -3.5, 3.5))
        draft_ts = parse_epoch(req.draft.created_at_epoch, req.draft.scheduled_at_utc)

        s_pairs: list[tuple[float, float]] = []
        for h in req.history:
            if h.is_repost_of_other:
                continue
            t_j = parse_epoch(h.created_at_epoch, h.created_at_utc, default=draft_ts - 3.0 * 86400.0)
            is_s = (t_j <= draft_ts - SETTLEMENT_GAP_SECONDS + 1e-6) and (h.is_settled_48h is not False)
            if is_s and h.views is not None and math.isfinite(float(h.views)) and float(h.views) >= 0.0:
                s_pairs.append((t_j, float(h.views)))
        s_pairs.sort(key=lambda x: x[0])
        s_ts = [p[0] for p in s_pairs]
        s_v = [p[1] for p in s_pairs]

        if s_v:
            v_arr = np.asarray(s_v[-60:], dtype=np.float64)
            t_arr = np.asarray(s_ts[-60:], dtype=np.float64)
            w = np.exp(-(LN2 / 14.0) * np.maximum((draft_ts - t_arr) / 86400.0, 0.0))
            med_u, delta_u, n_eff = _weighted_log_quantile_curve(np.log1p(v_arr), w)
        else:
            v_arr = np.empty(0, dtype=np.float64)
            t_arr = np.empty(0, dtype=np.float64)
            med_u, delta_u, n_eff = log1p_anchor, self.delta_within_prior, 0.0

        w_loc = n_eff / (n_eff + 3.0)
        loc = w_loc * med_u + (1.0 - w_loc) * log1p_anchor if math.isfinite(med_u) else log1p_anchor
        w_shp = n_eff / (n_eff + 8.0)
        delta = w_shp * delta_u + (1.0 - w_shp) * self.delta_within_prior
        lq_curve = np.maximum(0.0, loc + math.sqrt(1.0 + 1.0 / (n_eff + 2.0)) * delta)[None, :]
        q_cop = self._eval_copula(lq_curve, np.array([s_tilde]), self.rho, self.gamma, self.shift)

        # Online TTA branch (uses hist_rows_settled when available, else fast scalar Bayesian intercept+slope TTA!)
        if hist_rows_settled is not None and len(hist_rows_settled) >= 2 and len(hist_rows_settled) == len(v_arr):
            s_h = self.ranker.predict(hist_rows_settled[:, self.sf_indices])
            phi_h = self._build_phi(hist_rows_settled, s_h)
            phi_t = self._build_phi(x_row[None, :], np.array([s_raw]))[0]
            mu_tta, v_ep = _solve_online_tta_ridge(phi_h, np.log1p(v_arr), v_arr, (draft_ts - t_arr) / 86400.0, phi_t)
            sig = self.sigma_w_prior * math.sqrt(1.0 + 0.15 * v_ep)
        else:
            # Closed-form Bayesian intercept adaptation strictly from settled history + global ranker slope
            mu_tta = loc + 0.30 * self.sigma_w_prior * s_tilde
            sig = self.sigma_w_prior * math.sqrt(1.0 + 0.4 / (n_eff + 1.0))

        q_tta = np.maximum(0.0, np.expm1(np.clip(mu_tta + sig * Z_TAU_21, 0.0, 16.5)))[None, :]
        _, q_pool = pool_lop_batch([q_cop, q_tta], [self.w_copula, 1.0 - self.w_copula], return_q21=True)
        assert q_pool is not None
        return q_pool[0]
