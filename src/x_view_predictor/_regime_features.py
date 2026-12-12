"""Wave 4 Breakthrough W4-A & W4-B Strictly Causal Regime & Time-Decayed Feature Helpers.

Implements:
- W4-A: Exponentially time-decayed `1/max(y, 10)` weighted medians (`HL = 3d, 7d, 14d, 30d`)
  for both pooled all-non-RT and same-`post_type`, PLUS forensic format-matched causal history
  (`has_external_link` and `has_media` 14d-decayed weighted medians & flop rates).
- W4-B: Causal regime-shift / shadowban changepoint detectors (`cusum_down`, `cusum_up`,
  `last3_vs_prior_log_wmed`, `last5_min_vs_med`, `last3_max_vs_med`, `run_len_below_med`,
  `run_len_above_med`, `run_len_flops`, `recent5_vol_ratio`, `days_since_last_settled`,
  `recent5_flop_rate`, `recent5_lt10_rate`, `td7d_over_wmed30`).

Shared verbatim between single-request and batch extraction for exact 0.0 numerical parity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

LN2: float = math.log(2.0)
LAM_3D: float = LN2 / 3.0
LAM_7D: float = LN2 / 7.0
LAM_14D: float = LN2 / 14.0
LAM_30D: float = LN2 / 30.0
W_MAX: int = 64
W_MED30: int = 30

W4_KERNEL_COLS: tuple[str, ...] = (
    # Pooled all-non-RT (21)
    "w4_all_td_wmed10_hl3d",
    "w4_all_td_wmed10_hl7d",
    "w4_all_td_wmed10_hl14d",
    "w4_all_td_wmed10_hl30d",
    "w4_all_n_eff_hl7d",
    "w4_all_cusum_down",
    "w4_all_cusum_up",
    "w4_all_last3_log_wmed10",
    "w4_all_last3_vs_prior_log_wmed",
    "w4_all_last5_min_vs_med",
    "w4_all_last3_max_vs_med",
    "w4_all_run_len_below_med",
    "w4_all_run_len_above_med",
    "w4_all_run_len_flops",
    "w4_all_recent5_vol_ratio",
    "w4_days_since_last_settled_all",
    "w4_all_recent5_flop_rate",
    "w4_all_recent5_lt10_rate",
    "w4_all_last1_log_views",
    "w4_all_last5_mean_log",
    "w4_all_td7d_over_wmed30",
    # Same post_type (21)
    "w4_same_td_wmed10_hl3d",
    "w4_same_td_wmed10_hl7d",
    "w4_same_td_wmed10_hl14d",
    "w4_same_td_wmed10_hl30d",
    "w4_same_n_eff_hl7d",
    "w4_same_cusum_down",
    "w4_same_cusum_up",
    "w4_same_last3_log_wmed10",
    "w4_same_last3_vs_prior_log_wmed",
    "w4_same_last5_min_vs_med",
    "w4_same_last3_max_vs_med",
    "w4_same_run_len_below_med",
    "w4_same_run_len_above_med",
    "w4_same_run_len_flops",
    "w4_same_recent5_vol_ratio",
    "w4_days_since_last_settled_same",
    "w4_same_recent5_flop_rate",
    "w4_same_recent5_lt10_rate",
    "w4_same_last1_log_views",
    "w4_same_last5_mean_log",
    "w4_same_td7d_over_wmed30",
    # Format-matched same-post_type (6)
    "w4_fmt_link_log_td_wmed10_hl14d",
    "w4_fmt_link_n",
    "w4_fmt_link_flop_rate",
    "w4_fmt_media_log_td_wmed10_hl14d",
    "w4_fmt_media_n",
    "w4_fmt_media_flop_rate",
)

W4_DERIVED_COLS: tuple[str, ...] = (
    "w4_same_log_td_wmed10_hl3d",
    "w4_same_log_td_wmed10_hl7d",
    "w4_same_log_td_wmed10_hl14d",
    "w4_same_log_td_wmed10_hl30d",
    "w4_all_log_td_wmed10_hl3d",
    "w4_all_log_td_wmed10_hl7d",
    "w4_all_log_td_wmed10_hl14d",
    "w4_all_log_td_wmed10_hl30d",
    "w4_eb_td_wmed10_hl7d",
    "w4_eb_td_wmed10_hl14d",
    "w4_guarded_td_wmed10_hl7d",
    "w4_guarded_td_wmed10_hl14d",
    "w4_same_log_td7d_minus_wmed30",
    "w4_all_log_td7d_minus_wmed30",
    "w4_same_log_td3d_minus_td30d",
    "w4_all_log_td3d_minus_td30d",
    "w4_fmt_link_log_ratio",
    "w4_fmt_media_log_ratio",
    "w4_td7d_vs_prior_log",
    "w4_cusum_down_x_vol",
    "w4_cusum_down_x_anchor",
    "w4_cusum_net",
)


class CusumTracker:
    """Running strictly causal downward & upward CUSUM tracker on `log1p(views)`."""

    __slots__ = ("count", "ema", "cusum_down", "cusum_up")

    def __init__(self) -> None:
        self.count: int = 0
        self.ema: float = 0.0
        self.cusum_down: float = 0.0
        self.cusum_up: float = 0.0

    def update(self, views: float) -> None:
        lv = math.log1p(views if views > 0.0 else 0.0)
        if self.count == 0:
            self.ema = lv
            self.cusum_down = 0.0
            self.cusum_up = 0.0
        else:
            d_down = (self.ema - lv) - 0.30
            d_up = (lv - self.ema) - 0.30
            self.cusum_down = max(0.0, self.cusum_down + d_down)
            self.cusum_up = max(0.0, self.cusum_up + d_up)
            self.ema = 0.85 * self.ema + 0.15 * lv
        self.count += 1


def _wmed_sorted_val_age(pairs: list[tuple[float, float]], lam_per_day: float) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    if n == 1:
        return pairs[0][0]
    weights: list[float] = []
    total_w = 0.0
    for val, age_d in pairs:
        denom = val if val > 10.0 else 10.0
        decay = math.exp(-lam_per_day * age_d) if lam_per_day > 0.0 else 1.0
        w = decay / denom
        weights.append(w)
        total_w += w
    if total_w <= 0.0:
        return pairs[n // 2][0]
    half = 0.5 * total_w
    tol = 1e-12 * total_w
    cum = 0.0
    for k, (val, _) in enumerate(pairs):
        cum += weights[k]
        if cum >= half - tol:
            if abs(cum - half) <= tol and (k + 1) < n:
                return 0.5 * (val + pairs[k + 1][0])
            return val
    return pairs[-1][0]


def _unweighted_median(vals: Sequence[float]) -> float:
    n = len(vals)
    if n == 0:
        return float("nan")
    s = sorted(vals)
    mid = n // 2
    return s[mid] if (n % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])


def _sample_std_log1p(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return float("nan")
    logs = [math.log1p(v if v > 0.0 else 0.0) for v in vals]
    mean = sum(logs) / n
    sq = sum((lv - mean) ** 2 for lv in logs)
    return math.sqrt(sq / (n - 1))


def compute_21_regime_stats(
    seq_ts: Sequence[float],
    seq_v: Sequence[float],
    t_i: float,
    cusum_down: float,
    cusum_up: float,
) -> tuple[float, ...]:
    """Compute the 21 W4-A + W4-B regime features for a chronological settled sequence."""
    n_seq = len(seq_v)
    if n_seq == 0:
        return (float("nan"),) * 21

    start64 = max(0, n_seq - W_MAX)
    va64: list[tuple[float, float]] = []
    n_eff_7d = 0.0
    for k in range(start64, n_seq):
        v = seq_v[k]
        if v < 0.0:
            v = 0.0
        age = max(0.0, (t_i - seq_ts[k]) / 86400.0)
        va64.append((v, age))
        n_eff_7d += math.exp(-LAM_7D * age)

    va64.sort(key=lambda t: t[0])
    td3 = _wmed_sorted_val_age(va64, LAM_3D)
    td7 = _wmed_sorted_val_age(va64, LAM_7D)
    td14 = _wmed_sorted_val_age(va64, LAM_14D)
    td30 = _wmed_sorted_val_age(va64, LAM_30D)

    start30 = max(0, n_seq - W_MED30)
    win30 = [max(0.0, seq_v[k]) for k in range(start30, n_seq)]
    med30 = _unweighted_median(win30)
    log_med30 = math.log1p(max(0.0, med30))

    va30 = sorted((v, 0.0) for v in win30)
    wmed30 = _wmed_sorted_val_age(va30, 0.0)

    win3 = win30[-3:]
    last3_max = max(win3)
    wmed_last3 = _wmed_sorted_val_age(sorted((v, 0.0) for v in win3), 0.0)
    last3_log_wmed10 = math.log1p(max(0.0, wmed_last3))

    last3_vs_prior = float("nan")
    if n_seq >= 4:
        pr_end = n_seq - 3
        pr_start = max(0, pr_end - 27)
        va_pr = sorted((max(0.0, seq_v[k]), 0.0) for k in range(pr_start, pr_end))
        wmed_pr = _wmed_sorted_val_age(va_pr, 0.0)
        last3_vs_prior = last3_log_wmed10 - math.log1p(max(0.0, wmed_pr))

    win5 = win30[-5:]
    m5 = len(win5)
    flop_thresh = 0.30 * max(med30, 10.0)
    last5_min = min(win5)
    last5_log_mean = sum(math.log1p(v) for v in win5) / m5
    last5_flop_rate = sum(1 for v in win5 if v < flop_thresh) / m5
    last5_lt10_rate = sum(1 for v in win5 if v < 10.0) / m5
    last5_min_vs_med = math.log1p(last5_min) - log_med30
    last3_max_vs_med = math.log1p(last3_max) - log_med30

    run_below = 0
    for k in range(len(win30) - 1, -1, -1):
        if win30[k] < med30:
            run_below += 1
        else:
            break
    run_above = 0
    for k in range(len(win30) - 1, -1, -1):
        if win30[k] > med30:
            run_above += 1
        else:
            break
    run_flops = 0
    for k in range(len(win30) - 1, -1, -1):
        if win30[k] < flop_thresh:
            run_flops += 1
        else:
            break

    vol_ratio = float("nan")
    if m5 >= 3 and len(win30) >= 5:
        s5 = _sample_std_log1p(win5)
        s30 = _sample_std_log1p(win30)
        if math.isfinite(s5) and math.isfinite(s30):
            vol_ratio = s5 / (s30 + 0.15)

    days_since = max(0.0, (t_i - seq_ts[-1]) / 86400.0)
    last1_log = math.log1p(max(0.0, seq_v[-1]))
    ratio_td7_w30 = min(50.0, max(0.01, td7 / max(wmed30, 1.0)))

    return (
        td3,
        td7,
        td14,
        td30,
        n_eff_7d,
        cusum_down,
        cusum_up,
        last3_log_wmed10,
        last3_vs_prior,
        last5_min_vs_med,
        last3_max_vs_med,
        float(run_below),
        float(run_above),
        float(run_flops),
        vol_ratio,
        days_since,
        last5_flop_rate,
        last5_lt10_rate,
        last1_log,
        last5_log_mean,
        ratio_td7_w30,
    )


def compute_format_matched_stats(
    seq_ts: Sequence[float],
    seq_v: Sequence[float],
    seq_flag: Sequence[int],
    target_flag: int,
    t_i: float,
    same_med30: float,
) -> tuple[float, float, float]:
    """Compute `(log_td14_wmed10, match_count, flop_rate)` for format-matched settled history."""
    n_seq = len(seq_v)
    if n_seq == 0:
        return float("nan"), 0.0, float("nan")

    va: list[tuple[float, float]] = []
    total_match = 0
    n_flops = 0
    flop_thresh = 0.30 * (same_med30 if (math.isfinite(same_med30) and same_med30 > 10.0) else 10.0)

    for k in range(n_seq - 1, -1, -1):
        if seq_flag[k] == target_flag:
            total_match += 1
            if len(va) < W_MAX:
                v = max(0.0, seq_v[k])
                age = max(0.0, (t_i - seq_ts[k]) / 86400.0)
                va.append((v, age))
                if v < flop_thresh:
                    n_flops += 1

    if not va:
        return float("nan"), float(total_match), float("nan")

    va.sort(key=lambda t: t[0])
    td14 = _wmed_sorted_val_age(va, LAM_14D)
    return math.log1p(max(0.0, td14)), float(total_match), float(n_flops) / len(va)


def guard_upside_scalar(x: float, prior: float, has_fol: bool, cap: float = 3.0) -> float:
    """Smoothly cap extreme upside promoted/botted bursts above follower-band prior."""
    if has_fol and x > prior:
        return prior + cap * math.tanh((x - prior) / cap)
    return x


def compute_w4_derived_dict(
    k_vals: Sequence[float],
    *,
    n_settled_same: float,
    n_settled_all: float,
    prior_logmean: float,
    prior_wmed10: float,
    has_fol: bool,
    same_log_wmed30: float,
    all_log_wmed30: float,
    shrunk_sigma_l: float,
) -> dict[str, float]:
    """Compute the 22 derived W4-A/W4-B features from the 48 kernel stats."""
    def _slog(v: float) -> float:
        return math.log1p(max(0.0, v)) if math.isfinite(v) else float("nan")

    a_td3, a_td7, a_td14, a_td30 = _slog(k_vals[0]), _slog(k_vals[1]), _slog(k_vals[2]), _slog(k_vals[3])
    s_td3, s_td7, s_td14, s_td30 = _slog(k_vals[21]), _slog(k_vals[22]), _slog(k_vals[23]), _slog(k_vals[24])
    prior_wm = math.log1p(max(0.0, prior_wmed10))

    s7_f = s_td7 if math.isfinite(s_td7) else prior_wm
    a7_f = a_td7 if math.isfinite(a_td7) else prior_wm
    eb_td7 = (n_settled_same * s7_f + 3.0 * ((n_settled_all * a7_f + 2.0 * prior_wm) / (n_settled_all + 2.0))) / (n_settled_same + 3.0)
    grd_td7 = guard_upside_scalar(eb_td7, prior_logmean, has_fol, cap=2.8)

    s14_f = s_td14 if math.isfinite(s_td14) else prior_wm
    a14_f = a_td14 if math.isfinite(a_td14) else prior_wm
    eb_td14 = (n_settled_same * s14_f + 3.0 * ((n_settled_all * a14_f + 2.0 * prior_wm) / (n_settled_all + 2.0))) / (n_settled_same + 3.0)
    grd_td14 = guard_upside_scalar(eb_td14, prior_logmean, has_fol, cap=2.8)

    s_td7_m_w30 = (s_td7 - same_log_wmed30) if (math.isfinite(s_td7) and math.isfinite(same_log_wmed30)) else float("nan")
    a_td7_m_w30 = (a_td7 - all_log_wmed30) if (math.isfinite(a_td7) and math.isfinite(all_log_wmed30)) else float("nan")
    s_td3_m_30 = (s_td3 - s_td30) if (math.isfinite(s_td3) and math.isfinite(s_td30)) else float("nan")
    a_td3_m_30 = (a_td3 - a_td30) if (math.isfinite(a_td3) and math.isfinite(a_td30)) else float("nan")

    fmt_lnk = float(k_vals[42])
    fmt_med = float(k_vals[45])
    fmt_lnk_rat = (fmt_lnk - s_td14) if (math.isfinite(fmt_lnk) and math.isfinite(s_td14)) else float("nan")
    fmt_med_rat = (fmt_med - s_td14) if (math.isfinite(fmt_med) and math.isfinite(s_td14)) else float("nan")

    cd_s, cu_s = float(k_vals[26]), float(k_vals[27])
    cd_a, cu_a = float(k_vals[5]), float(k_vals[6])
    cd_eff = cd_s if math.isfinite(cd_s) else cd_a
    cu_eff = cu_s if math.isfinite(cu_s) else cu_a

    sl = shrunk_sigma_l if math.isfinite(shrunk_sigma_l) else 0.75
    cd_x_vol = (cd_eff / (sl + 0.2)) if math.isfinite(cd_eff) else float("nan")
    cd_x_anc = (cd_eff * grd_td7) if math.isfinite(cd_eff) else float("nan")
    c_net = (cu_eff - cd_eff) if (math.isfinite(cu_eff) and math.isfinite(cd_eff)) else float("nan")

    vals = (
        s_td3, s_td7, s_td14, s_td30,
        a_td3, a_td7, a_td14, a_td30,
        eb_td7, eb_td14, grd_td7, grd_td14,
        s_td7_m_w30, a_td7_m_w30, s_td3_m_30, a_td3_m_30,
        fmt_lnk_rat, fmt_med_rat,
        eb_td7 - prior_logmean, cd_x_vol, cd_x_anc, c_net,
    )
    return {name: float(np.float32(v)) for name, v in zip(W4_DERIVED_COLS, vals, strict=True)}
