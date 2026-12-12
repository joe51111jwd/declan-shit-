"""Self-contained, 100% leak-free `t=0` feature extractor for X Post View Prediction.

Hard Zero-Leakage Invariants enforced inside BOTH `extract_features_single` and `extract_features_batch`:
1. Any historical post with `t_j >= t_i` is HARD-IGNORED completely.
2. Any historical post with `t_j > t_i - 48h` OR `is_settled_48h is False` has its views and
   engagement metrics HARD-IGNORED, while retaining timestamps/text/media/post_type strictly
   for 48-hour Author Diversity cadence and causal FWL centering.
3. Exact shared row-level feature computations ensure batch-vs-single parity `< 1e-5`.
"""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from ._regime_features import (
    W4_KERNEL_COLS,
    CusumTracker,
    compute_21_regime_stats,
    compute_format_matched_stats,
    compute_w4_derived_dict,
    guard_upside_scalar,
)
from .math_decoder import weighted_median_sprout
from .schemas import PredictionRequest, parse_epoch
from .sprout_baseline import GROK, URL_PATTERN, utf16_len

SETTLEMENT_GAP_SECONDS: float = 48.0 * 3600.0  # 172,800s
TWITTER_EPOCH_MS: int = 1288834974657
MIN_VALID_SF_SEC: float = 1293840000.0  # 2011-01-01
MAX_VALID_SF_SEC: float = 1924992000.0  # 2031-01-01

POST_TYPE_TO_CODE: dict[str, int] = {
    "original": 0,
    "quote": 1,
    "reply": 2,
    "thread_root": 3,
    "thread_continuation": 4,
}
MEDIA_KIND_TO_ID: dict[str, int] = {"none": 0, "photo": 1, "video": 2, "gif": 3}
NONPROSE_LANGS: frozenset[str] = frozenset({"zxx", "qme", "und", "qht", "qam", "art"})

LN2: float = math.log(2.0)
LAM_3D_SEC: float = LN2 / (3.0 * 86400.0)
LAM_14D_SEC: float = LN2 / (14.0 * 86400.0)
LAM_30D_SEC: float = LN2 / (30.0 * 86400.0)

HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)")
MENTION_RE = re.compile(r"(?<!\w)@([A-Za-z0-9_]{1,15})\b")
LEADING_MENTIONS_RE = re.compile(r"^(?:@[A-Za-z0-9_]{1,15}\s+)+")
DIGIT_RE = re.compile(r"\d")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
LIST_BULLET_RE = re.compile(r"(?:^|\n)\s*(?:[-•*]|\d+[.)])\s")
QUOTE_CHAR_RE = re.compile(r'["“”]')

BAIT_REPLY_RE = re.compile(
    r"\b(comment below|reply with|drop your|thoughts\??\s*👇|agree or disagree|"
    r"rate 1[-–]10|let me know (?:in the )?(?:comments|replies)|"
    r"tell me (?:in the )?(?:comments|replies)|what do you think\??\s*👇|sound off)\b",
    re.IGNORECASE | re.ASCII,
)
BAIT_SHARE_RE = re.compile(
    r"\b(retweet if|rt if|repost (?:this|if)|share (?:this|with)|"
    r"bookmark this|save this for later|tag a friend|spread the word|boost this)\b",
    re.IGNORECASE | re.ASCII,
)
BAIT_FOLLOW_DM_RE = re.compile(
    r"\b(let'?s connect|drop (?:a )?(?:follow|your)|follow (?:me|for|back)|"
    r"f4f|dm me|link in bio|check my bio)\b",
    re.IGNORECASE | re.ASCII,
)
BAIT_CLICK_RE = re.compile(
    r"\b(click (?:the )?link|full story (?:here|below)|read more\s*👇|"
    r"thread\s*👇|watch (?:till|until) the end|link below|see more below)\b",
    re.IGNORECASE | re.ASCII,
)

# Calibrated real-X follower power-law baseline (48h views on random X accounts)
DEFAULT_FOLLOWER_ANCHORS_48H: tuple[tuple[float, float], ...] = (
    (0.0, 11.5),
    (10.0, 15.4),
    (30.0, 20.0),
    (100.0, 26.0),
    (300.0, 34.0),
    (1_000.0, 72.0),
    (3_000.0, 135.0),
    (10_000.0, 336.0),
    (20_000.0, 690.0),
    (100_000.0, 2_800.0),
    (1_000_000.0, 16_000.0),
)

FWL_COLS: tuple[str, ...] = (
    "clean_chars",
    "word_count",
    "mention_count",
    "starts_with_at",
    "hashtag_count",
    "link_count",
    "has_media",
    "is_video",
    "k_orig_48h",
    "log1p_dt_prev_same",
    "is_reply",
    "is_quote",
    "is_root",
)


def default_follower_baseline_48h(followers: float | None) -> float:
    """Smooth log-log power-law 48h baseline calibrated to real X random accounts."""
    if followers is None or not math.isfinite(float(followers)):
        return 35.0
    c = max(0.0, float(followers))
    anchors = DEFAULT_FOLLOWER_ANCHORS_48H
    if c >= anchors[-1][0]:
        return anchors[-1][1]
    for i in range(1, len(anchors)):
        x1, y1 = anchors[i]
        x0, y0 = anchors[i - 1]
        if c <= x1:
            t = (math.log1p(c) - math.log1p(x0)) / max(math.log1p(x1) - math.log1p(x0), 1e-9)
            return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))
    return anchors[-1][1]


def parse_snowflake_int(val: Any, expected_epoch: float | None = None) -> int | None:
    """Parse 64-bit X Snowflake ID from exact int string OR CSV float scientific notation."""
    if val is None:
        return None
    st = str(val).strip()
    if not st or st.lower() in ("nan", "none", "null"):
        return None
    sf: int | None = None
    if st.isdigit() and len(st) >= 17:
        sf = int(st)
    elif "e+" in st or "E+" in st:
        try:
            fv = float(st)
            if math.isfinite(fv) and 1e16 <= fv <= 9e18:
                sf = int(round(fv))
        except ValueError:
            return None
    if sf is None or sf <= (1 << 40):
        return None
    sec = ((sf >> 22) + TWITTER_EPOCH_MS) / 1000.0
    if sec < MIN_VALID_SF_SEC or sec > MAX_VALID_SF_SEC:
        return None
    if expected_epoch is not None and math.isfinite(expected_epoch) and abs(sec - expected_epoch) > 86400.0:
        return None
    return sf


def compute_is_root_and_conv_age(
    post_id: Any, conv_id: Any, created_at_epoch: float
) -> tuple[float, float, str | None, str | None]:
    """Compute `(is_root, conv_age_sec, canon_post_key, canon_conv_key)` safely."""
    pid_s = "" if post_id is None else str(post_id).strip()
    cid_s = "" if conv_id is None else str(conv_id).strip()
    if pid_s.lower() in ("nan", "none"):
        pid_s = ""
    if cid_s.lower() in ("nan", "none"):
        cid_s = ""

    p_sf = parse_snowflake_int(pid_s, expected_epoch=created_at_epoch)
    canon_pid = f"sf:{p_sf >> 22}" if p_sf is not None else (pid_s or None)
    if not cid_s:
        return float("nan"), float("nan"), canon_pid, None

    c_sf = parse_snowflake_int(cid_s)
    canon_cid = f"sf:{c_sf >> 22}" if c_sf is not None else cid_s
    if pid_s and pid_s == cid_s:
        return 1.0, 0.0 if (p_sf is not None and c_sf is not None) else float("nan"), canon_pid, canon_cid
    if p_sf is not None and c_sf is not None:
        if abs(p_sf - c_sf) <= 10_000:
            return 1.0, 0.0, canon_pid, canon_cid
        p_sec = ((p_sf >> 22) + TWITTER_EPOCH_MS) / 1000.0
        c_sec = ((c_sf >> 22) + TWITTER_EPOCH_MS) / 1000.0
        return 0.0, max(0.0, p_sec - c_sec), canon_pid, canon_cid
    if c_sf is not None:
        c_sec = ((c_sf >> 22) + TWITTER_EPOCH_MS) / 1000.0
        return 0.0, max(0.0, float(created_at_epoch) - c_sec), canon_pid, canon_cid
    return 0.0, float("nan"), canon_pid, canon_cid


class AuthorLookup:
    """Optional handle -> `(followers, is_blue, follow_ratio)` lookup for parent/mention context."""

    def __init__(self, table: Mapping[str, tuple[float, float, float]] | None = None) -> None:
        self._table: dict[str, tuple[float, float, float]] = {
            k.lower().lstrip("@"): v for k, v in (table or {}).items()
        }

    def lookup(self, handle: str | None) -> tuple[float, float, float] | None:
        if not handle:
            return None
        return self._table.get(str(handle).strip().lower().lstrip("@"))

    @classmethod
    def from_parquet(cls, path: str) -> AuthorLookup:
        df = pd.read_parquet(path)
        h_col = "username_lower" if "username_lower" in df.columns else "handle"
        f_col = "followers" if "followers" in df.columns else "followers_count"
        fg_col = "following" if "following" in df.columns else "following_count"
        tbl: dict[str, tuple[float, float, float]] = {}
        handles = df[h_col].astype(str).str.lower().str.lstrip("@").tolist()
        fols = pd.to_numeric(df[f_col], errors="coerce").to_numpy(dtype=np.float64)
        blues = pd.to_numeric(df.get("is_blue", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(dtype=np.float64)
        if "follow_ratio" in df.columns:
            frats = pd.to_numeric(df["follow_ratio"], errors="coerce").to_numpy(dtype=np.float64)
        elif fg_col in df.columns:
            fngs = pd.to_numeric(df[fg_col], errors="coerce").to_numpy(dtype=np.float64)
            frats = fols / np.maximum(fngs, 1.0)
        else:
            frats = np.full(len(df), np.nan, dtype=np.float64)
        for h, f, b, fr in zip(handles, fols, blues, frats, strict=True):
            if not h or not math.isfinite(f):
                continue
            tbl[h] = (float(f), float(b) if math.isfinite(b) else float("nan"), float(fr) if math.isfinite(fr) else float("nan"))
        return cls(tbl)


class FollowerBandEBPrior:
    """Strictly training-fold-only Empirical Bayes prior by `(follower_band, post_type)`.

    Uses adaptive `k0`: `k0=3.0` when followers are observed, and mass-balanced `k0=2.0`
    when followers are missing so diffuse priors never crush high-view OOD accounts.
    """

    def __init__(
        self,
        *,
        n_bins: int = 10,
        n_eb_quantiles: int = 15,
        k0_with_followers: float = 3.0,
        k0_null_followers: float = 2.0,
        k_hier_pool: float = 2.0,
    ) -> None:
        self.n_bins = int(n_bins)
        self.n_eb_quantiles = int(n_eb_quantiles)
        self.k0_with_followers = float(k0_with_followers)
        self.k0_null_followers = float(k0_null_followers)
        self.k_hier_pool = float(k_hier_pool)
        self.edges: np.ndarray | None = None
        self.has_followers: bool = False
        self._stats: dict[tuple[int | None, int], tuple[float, float, float, np.ndarray]] = {}
        self._type_ratio: dict[tuple[int | None, int], float] = {}
        self._init_default()

    def _init_default(self) -> None:
        arr = np.array([10.0, 15.0, 22.0, 35.0, 60.0, 110.0, 220.0], dtype=np.float64)
        self._stats[(None, -1)] = (25.0, math.log1p(35.0), 1.15, arr)
        for pt, rat in ((0, 1.0), (1, 0.80), (2, 0.38)):
            self._stats[(None, pt)] = (25.0 * rat, math.log1p(35.0 * rat), 1.15, arr * rat)
            self._type_ratio[(None, pt)] = rat

    @staticmethod
    def _summarize(views: np.ndarray, q_grid: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        wmed = weighted_median_sprout(views)
        lv = np.log1p(np.maximum(views, 0.0))
        lmean = float(np.mean(lv))
        lstd = float(np.std(lv, ddof=1)) if len(lv) >= 2 else 1.0
        eb_vals = np.quantile(views, q_grid).astype(np.float64)
        return float(wmed), lmean, lstd, eb_vals

    def fit(self, train_posts: pd.DataFrame) -> FollowerBandEBPrior:
        views = pd.to_numeric(train_posts["views"], errors="coerce").to_numpy(dtype=np.float64)
        pt_arr = train_posts["post_type"].astype(str).to_numpy()
        pt_codes = np.array([POST_TYPE_TO_CODE.get(p, 0) for p in pt_arr], dtype=np.int8)
        valid_v = np.isfinite(views) & (views >= 0.0)
        v_all = views[valid_v]
        pt_all = pt_codes[valid_v]
        if len(v_all) == 0:
            return self

        self._stats.clear()
        self._type_ratio.clear()
        q_grid = (np.arange(self.n_eb_quantiles, dtype=np.float64) + 0.5) / self.n_eb_quantiles
        self._stats[(None, -1)] = self._summarize(v_all, q_grid)
        g_wmed = self._stats[(None, -1)][0]
        for pt in (0, 1, 2):
            sub_v = v_all[pt_all == pt]
            self._stats[(None, pt)] = self._summarize(sub_v, q_grid) if len(sub_v) >= 20 else self._stats[(None, -1)]
            self._type_ratio[(None, pt)] = self._stats[(None, pt)][0] / max(g_wmed, 1.0)

        if "followers_count" in train_posts.columns:
            fol = pd.to_numeric(train_posts["followers_count"], errors="coerce").to_numpy(dtype=np.float64)
            mask = valid_v & np.isfinite(fol) & (fol >= 0.0)
            if int(np.sum(mask)) >= self.n_bins * 5:
                qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
                edges = np.unique(np.quantile(fol[mask], qs))
                if len(edges) >= 1:
                    self.edges = edges
                    self.has_followers = True
                    bins = np.searchsorted(edges, fol[mask], side="right")
                    v_f, pt_f = views[mask], pt_codes[mask]
                    for b in range(len(edges) + 1):
                        bm = bins == b
                        bv = v_f[bm]
                        if len(bv) < 10:
                            continue
                        self._stats[(b, -1)] = self._summarize(bv, q_grid)
                        bw = self._stats[(b, -1)][0]
                        for pt in (0, 1, 2):
                            sbv = bv[pt_f[bm] == pt]
                            if len(sbv) >= 20:
                                self._stats[(b, pt)] = self._summarize(sbv, q_grid)
                            else:
                                gr = self._type_ratio[(None, pt)]
                                w0, lm0, ls0, eb0 = self._stats[(b, -1)]
                                self._stats[(b, pt)] = (max(1.0, w0 * gr), lm0 + math.log(max(gr, 1e-3)), ls0, np.maximum(0.0, eb0 * gr))
                            self._type_ratio[(b, pt)] = self._stats[(b, pt)][0] / max(bw, 1.0)
        return self

    def lookup(self, followers: float, pt_code: int) -> tuple[float, float, float, np.ndarray, int | None]:
        b: int | None = None
        if self.has_followers and self.edges is not None and math.isfinite(followers):
            b = int(np.searchsorted(self.edges, followers, side="right"))
        elif not self.has_followers and math.isfinite(followers):
            # Untrained fallback: scale smoothly with real-X follower curve
            base48 = default_follower_baseline_48h(followers)
            rat = self._type_ratio.get((None, pt_code), 1.0)
            v0 = max(1.0, base48 * rat)
            q_mult = np.array([0.18, 0.30, 0.45, 0.65, 0.85, 1.0, 1.3, 1.8, 2.8, 5.0], dtype=np.float64)
            return v0 * 0.72, math.log1p(v0), 1.15, v0 * q_mult, None

        st = self._stats.get((b, pt_code)) or self._stats.get((b, -1))
        if st is None:
            st = self._stats.get((None, pt_code), self._stats[(None, -1)])
            return st[0], st[1], st[2], st[3], None
        return st[0], st[1], st[2], st[3], b

    def compute_eb_anchors(
        self,
        *,
        followers: float,
        pt_code: int,
        all_win30: Sequence[float],
        same_win30: Sequence[float],
        all_wmed30: float,
    ) -> tuple[float, float, float, float, float]:
        """Compute `(prior_wmed, prior_logmean, prior_logstd, eb_wmed10_shrunk, eb_by_type_shrunk)`."""
        prior_wm, prior_lm, prior_ls, eb_vals_pt, b_eff = self.lookup(followers, pt_code)
        _, _, _, eb_vals_all, _ = self.lookup(followers, -1)
        use_fol = b_eff is not None or (not self.has_followers and math.isfinite(followers))
        k0 = self.k0_with_followers if use_fol else self.k0_null_followers

        # Pooled EB wmed10
        c_all = k0 / len(eb_vals_all)
        if not use_fol and len(all_win30) >= 1:
            tw_pr = float(np.sum(c_all / np.maximum(eb_vals_all, 10.0)))
            tw_dt = sum(1.0 / max(v, 10.0) for v in all_win30)
            scale = (self.k0_null_followers / len(all_win30)) * (tw_dt / max(tw_pr, 1e-12))
            eb_wmed10 = weighted_median_sprout(all_win30, extra_vals=eb_vals_all, extra_counts=np.full(len(eb_vals_all), c_all * scale))
        else:
            eb_wmed10 = weighted_median_sprout(all_win30, extra_vals=eb_vals_all, extra_counts=np.full(len(eb_vals_all), c_all))

        # Hierarchical by-type EB wmed10
        c_pt = k0 / len(eb_vals_pt)
        extra_v = list(eb_vals_pt)
        if not use_fol and len(same_win30) >= 1:
            tw_pr = float(np.sum(c_pt / np.maximum(eb_vals_pt, 10.0)))
            tw_dt = sum(1.0 / max(v, 10.0) for v in same_win30)
            scale_s = (self.k0_null_followers / len(same_win30)) * (tw_dt / max(tw_pr, 1e-12))
            extra_c = [c_pt * scale_s] * len(eb_vals_pt)
        else:
            extra_c = [c_pt] * len(eb_vals_pt)

        if math.isfinite(all_wmed30) and len(all_win30) > 0:
            t_rat = self._type_ratio.get((b_eff, pt_code), self._type_ratio.get((None, pt_code), 1.0))
            extra_v.append(max(1.0, all_wmed30 * t_rat))
            extra_c.append(self.k_hier_pool)

        eb_by_type = weighted_median_sprout(same_win30, extra_vals=extra_v, extra_counts=extra_c)
        return prior_wm, prior_lm, prior_ls, eb_wmed10, eb_by_type

    def to_state(self) -> dict[str, Any]:
        return {
            "n_bins": self.n_bins,
            "n_eb_quantiles": self.n_eb_quantiles,
            "k0_with_followers": self.k0_with_followers,
            "k0_null_followers": self.k0_null_followers,
            "k_hier_pool": self.k_hier_pool,
            "edges": None if self.edges is None else self.edges.tolist(),
            "has_followers": self.has_followers,
            "stats": {f"{k[0]}|{k[1]}": [v[0], v[1], v[2], v[3].tolist()] for k, v in self._stats.items()},
            "type_ratio": {f"{k[0]}|{k[1]}": v for k, v in self._type_ratio.items()},
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> FollowerBandEBPrior:
        obj = cls(
            n_bins=int(state["n_bins"]),
            n_eb_quantiles=int(state["n_eb_quantiles"]),
            k0_with_followers=float(state["k0_with_followers"]),
            k0_null_followers=float(state["k0_null_followers"]),
            k_hier_pool=float(state["k_hier_pool"]),
        )
        obj.edges = None if state["edges"] is None else np.asarray(state["edges"], dtype=np.float64)
        obj.has_followers = bool(state["has_followers"])
        obj._stats = {}
        for k_str, val in state["stats"].items():
            b_s, pt_s = k_str.split("|")
            b_k = None if b_s == "None" else int(b_s)
            obj._stats[(b_k, int(pt_s))] = (float(val[0]), float(val[1]), float(val[2]), np.asarray(val[3], dtype=np.float64))
        obj._type_ratio = {}
        for k_str, val in state["type_ratio"].items():
            b_s, pt_s = k_str.split("|")
            b_k = None if b_s == "None" else int(b_s)
            obj._type_ratio[(b_k, int(pt_s))] = float(val)
        return obj


def _parse_text_features(
    text: str,
    *,
    explicit_link_count: int | None = None,
    explicit_has_link: bool | None = None,
    explicit_hashtag_count: int | None = None,
    explicit_mention_count: int | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Extract strictly t=0 text craft, flop-cliff, and engagement-bait features."""
    raw = (text or "").strip()
    urls = URL_PATTERN.findall(raw)
    clean = URL_PATTERN.sub("", raw).strip()
    clean_chars = float(utf16_len(clean))
    raw_chars = float(utf16_len(raw))
    words = clean.split()
    word_count = float(len(words))
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count > 0 else 0.0

    # Leading @ vs .@ (11.5x flop cliff on leading @, safe on .@)
    starts_with_at = 1.0 if raw.startswith("@") else 0.0
    starts_with_dot_at = 1.0 if raw.startswith(".@") else 0.0
    body_after_lead = LEADING_MENTIONS_RE.sub("", raw)
    mentions_all = MENTION_RE.findall(raw)
    mid_mentions = len(MENTION_RE.findall(body_after_lead))
    hashtags_all = HASHTAG_RE.findall(raw)

    link_cnt = float(explicit_link_count) if explicit_link_count is not None else float(len(urls))
    has_ext_link = float(bool(explicit_has_link)) if explicit_has_link is not None else (1.0 if link_cnt > 0 else 0.0)
    hash_cnt = float(explicit_hashtag_count) if explicit_hashtag_count is not None else float(len(hashtags_all))
    ment_cnt = float(explicit_mention_count) if explicit_mention_count is not None else float(len(mentions_all))

    letters = [ch for ch in clean if ch.isalpha()]
    caps_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    first_line = clean.splitlines()[0] if clean else ""

    b_rep = 1.0 if BAIT_REPLY_RE.search(clean) else 0.0
    b_shr = 1.0 if BAIT_SHARE_RE.search(clean) else 0.0
    b_fol = 1.0 if BAIT_FOLLOW_DM_RE.search(clean) else 0.0
    b_clk = 1.0 if BAIT_CLICK_RE.search(clean) else 0.0

    feats = {
        "clean_chars": clean_chars,
        "raw_chars": raw_chars,
        "log1p_clean_chars": math.log1p(clean_chars),
        "word_count": word_count,
        "avg_word_len": avg_word_len,
        "is_short_lt50": 1.0 if clean_chars < 50.0 else 0.0,
        "is_med_140_280": 1.0 if (140.0 <= clean_chars < 280.0) else 0.0,
        "is_note_tweet_gt280": 1.0 if clean_chars >= 280.0 else 0.0,
        "newline_count": float(clean.count("\n")),
        "first_line_len": float(utf16_len(first_line)),
        "has_numbers": 1.0 if DIGIT_RE.search(clean) else 0.0,
        "caps_ratio": caps_ratio,
        "excl_count": float(clean.count("!")),
        # FIXES SPROUT BUG: checks "?" strictly AFTER URL stripping (ignores ?utm=...)
        "has_real_question": 1.0 if "?" in clean else 0.0,
        "emoji_count": float(len(EMOJI_RE.findall(clean))),
        "quote_char_count": float(len(QUOTE_CHAR_RE.findall(clean))),
        "has_list_or_bullet": 1.0 if LIST_BULLET_RE.search(clean) else 0.0,
        "starts_with_at": starts_with_at,
        "starts_with_dot_at": starts_with_dot_at,
        "mid_mention_count": float(mid_mentions),
        "link_count": link_cnt,
        "has_external_link": has_ext_link,
        "hashtag_count": hash_cnt,
        "mention_count": ment_cnt,
        "has_grok_tag": 1.0 if GROK.search(raw) else 0.0,
        "bait_reply": b_rep,
        "bait_share": b_shr,
        "bait_follow_dm": b_fol,
        "bait_click": b_clk,
        "bait_any": 1.0 if (b_rep + b_shr + b_fol + b_clk) > 0.0 else 0.0,
    }
    return feats, mentions_all


def _window_trajectory_stats(
    seq_ts: Sequence[float],
    seq_v: Sequence[float],
    t_i: float,
    prefix: str,
) -> tuple[dict[str, float], list[float], float]:
    """Compute causal trajectory & asymmetric dispersion stats on settled sequence."""
    n = len(seq_v)
    nan = float("nan")
    if n == 0:
        keys = (
            "wmed10_last30", "wmed10_last10", "log_wmed10_last30", "med_last30", "log_med_last30",
            "log1p_mean_last30", "ewma_3d", "ewma_14d", "ewma_30d", "momentum_3d_30d",
            "shadowban_cliff", "sigma_L", "sigma_R", "sigma_all", "skew_ratio",
            "q10", "q25", "q50", "q75", "q90", "iqr_log",
            "hist_flop_rate", "hist_breakout_rate", "hist_frac_lt10",
        )
        return {f"{prefix}_{k}": nan for k in keys}, [], nan

    win30 = [max(0.0, v) for v in seq_v[-30:]]
    win10 = win30[-10:]
    s30 = sorted(win30)
    wmed30 = weighted_median_sprout(s30)
    wmed10 = weighted_median_sprout(win10)
    n30 = len(s30)

    def _q(q_val: float) -> float:
        pos = (n30 - 1) * q_val
        lo, hi = math.floor(pos), math.ceil(pos)
        return s30[lo] + (s30[hi] - s30[lo]) * (pos - lo)

    q10, q25, q50, q75, q90 = _q(0.10), _q(0.25), _q(0.50), _q(0.75), _q(0.90)
    l30 = [math.log1p(v) for v in win30]
    log_med30 = math.log1p(q50)
    log_mean30 = sum(l30) / n30

    # Time-decayed log EWMAs over up to last 64 settled posts
    start64 = max(0, n - 64)
    w3 = w14 = w30 = s3 = s14 = s30_e = 0.0
    for k in range(start64, n):
        dt = max(0.0, t_i - seq_ts[k])
        lv = math.log1p(max(0.0, seq_v[k]))
        d3, d14, d30 = math.exp(-LAM_3D_SEC * dt), math.exp(-LAM_14D_SEC * dt), math.exp(-LAM_30D_SEC * dt)
        w3 += d3
        s3 += d3 * lv
        w14 += d14
        s14 += d14 * lv
        w30 += d30
        s30_e += d30 * lv
    ew3 = s3 / max(w3, 1e-12)
    ew14 = s14 / max(w14, 1e-12)
    ew30 = s30_e / max(w30, 1e-12)

    # Asymmetric left/right semivariance around log_med30
    if n30 >= 2:
        sq_all = sum((lv - log_med30) ** 2 for lv in l30)
        sigma_all = math.sqrt(sq_all / (n30 - 1))
        neg_d = [log_med30 - lv for lv in l30 if lv < log_med30]
        pos_d = [lv - log_med30 for lv in l30 if lv > log_med30]
        sigma_l = math.sqrt(sum(d * d for d in neg_d) / len(neg_d)) if neg_d else 0.15
        sigma_r = math.sqrt(sum(d * d for d in pos_d) / len(pos_d)) if pos_d else 0.15
        skew_ratio = sigma_r / max(sigma_l, 0.05)
    else:
        sigma_all = sigma_l = sigma_r = skew_ratio = nan

    flop_th = 0.30 * max(q50, 10.0)
    brk_th = 3.0 * max(q50, 10.0)
    flop_rate = sum(1 for v in win30 if v < flop_th) / n30
    brk_rate = sum(1 for v in win30 if v > brk_th) / n30
    lt10_rate = sum(1 for v in win30 if v < 10.0) / n30
    shadowban = 1.0 if (ew3 - ew30) < -0.9 else 0.0

    feats = {
        f"{prefix}_wmed10_last30": wmed30,
        f"{prefix}_wmed10_last10": wmed10,
        f"{prefix}_log_wmed10_last30": math.log1p(max(0.0, wmed30)),
        f"{prefix}_med_last30": q50,
        f"{prefix}_log_med_last30": log_med30,
        f"{prefix}_log1p_mean_last30": log_mean30,
        f"{prefix}_ewma_3d": ew3,
        f"{prefix}_ewma_14d": ew14,
        f"{prefix}_ewma_30d": ew30,
        f"{prefix}_momentum_3d_30d": ew3 - ew30,
        f"{prefix}_shadowban_cliff": shadowban,
        f"{prefix}_sigma_L": sigma_l,
        f"{prefix}_sigma_R": sigma_r,
        f"{prefix}_sigma_all": sigma_all,
        f"{prefix}_skew_ratio": skew_ratio,
        f"{prefix}_q10": q10,
        f"{prefix}_q25": q25,
        f"{prefix}_q50": q50,
        f"{prefix}_q75": q75,
        f"{prefix}_q90": q90,
        f"{prefix}_iqr_log": math.log1p(q75) - math.log1p(q25),
        f"{prefix}_hist_flop_rate": flop_rate,
        f"{prefix}_hist_breakout_rate": brk_rate,
        f"{prefix}_hist_frac_lt10": lt10_rate,
    }
    return feats, win30, wmed30


def _compute_derived_and_interactions(f: dict[str, float]) -> None:
    """In-place derived causal anchors, shrunk scales, and high-signal domain interactions."""
    def _num(key: str, default: float) -> float:
        v = f.get(key, float("nan"))
        return v if math.isfinite(v) else default

    ns = _num("n_settled_same", 0.0)
    na = _num("n_settled_all", 0.0)
    prior_lm = _num("eb_prior_logmean", 3.0)
    prior_ls = min(max(_num("eb_prior_logstd", 1.15), 0.4), 2.0)
    prior_wm = math.log1p(max(_num("eb_prior_wmed10", 15.0), 0.0))
    has_fol = math.isfinite(f.get("log1p_followers", float("nan")))

    s_ew = _num("same_ewma_14d", prior_lm)
    a_ew = _num("all_ewma_14d", prior_lm)
    s_med = _num("same_log_med_last30", s_ew)
    a_med = _num("all_log_med_last30", a_ew)
    s_wm = _num("same_log_wmed10_last30", prior_wm)
    a_wm = _num("all_log_wmed10_last30", prior_wm)

    a_shrunk = (na * (0.5 * a_ew + 0.5 * a_med) + 2.0 * prior_lm) / (na + 2.0)
    log_eb_med = (ns * (0.5 * s_ew + 0.5 * s_med) + 3.0 * a_shrunk) / (ns + 3.0)
    aw_shrunk = (na * a_wm + 2.0 * prior_wm) / (na + 2.0)
    log_eb_wmed = (ns * s_wm + 3.0 * aw_shrunk) / (ns + 3.0)

    grd_med = guard_upside_scalar(log_eb_med, prior_lm, has_fol, cap=3.0)
    grd_wmed = guard_upside_scalar(log_eb_wmed, prior_lm, has_fol, cap=2.8)

    a_sl = _num("all_sigma_L", prior_ls * 0.75)
    s_sl = _num("same_sigma_L", a_sl)
    shrunk_sl = (ns * s_sl + 4.0 * ((na * a_sl + 4.0 * (prior_ls * 0.75)) / (na + 4.0))) / (ns + 4.0)

    a_sr = _num("all_sigma_R", prior_ls)
    s_sr = _num("same_sigma_R", a_sr)
    shrunk_sr = (ns * s_sr + 4.0 * ((na * a_sr + 4.0 * prior_ls) / (na + 4.0))) / (ns + 4.0)

    a_sa = _num("all_sigma_all", prior_ls)
    s_sa = _num("same_sigma_all", a_sa)
    shrunk_sa = (ns * s_sa + 4.0 * ((na * a_sa + 4.0 * prior_ls) / (na + 4.0))) / (ns + 4.0)

    eb_wm_lin = _num("log1p_eb_wmed10_shrunk", prior_wm)
    eb_bt_lin = _num("log1p_eb_by_type_shrunk", prior_wm)
    base_wmed = grd_wmed if has_fol else eb_wm_lin
    base_med = grd_med if has_fol else (0.5 * eb_wm_lin + 0.5 * log_eb_med)

    n_eff7 = _num("w4_same_n_eff_hl7d", _num("w4_all_n_eff_hl7d", 0.0))
    w7 = 0.45 * (n_eff7 / (n_eff7 + 3.0))
    w14 = 0.35 * (n_eff7 / (n_eff7 + 1.5))
    w_base = max(0.20, 1.0 - w7 - w14)
    w_tot = w7 + w14 + w_base
    w7, w14, w_base = w7 / w_tot, w14 / w_tot, w_base / w_tot

    td7_g = _num("w4_guarded_td_wmed10_hl7d", base_wmed)
    td14_g = _num("w4_guarded_td_wmed10_hl14d", base_wmed)
    w4_td_wmed_guarded = w7 * td7_g + w14 * td14_g + w_base * base_wmed
    w4_td_med_guarded = 0.55 * base_med + 0.25 * td14_g + 0.20 * td7_g

    f["drv_log_eb_med_anchor"] = log_eb_med
    f["drv_log_eb_wmed_anchor"] = log_eb_wmed
    f["drv_log_eb_guarded_med"] = grd_med
    f["drv_log_eb_guarded_wmed"] = grd_wmed
    f["drv_w4_td_wmed_guarded"] = w4_td_wmed_guarded
    f["drv_w4_td_med_guarded"] = w4_td_med_guarded
    f["drv_log_eb_by_type_gap"] = log_eb_med - eb_bt_lin
    f["drv_inv_sqrt_n_same"] = 1.0 / math.sqrt(ns + 1.0)
    f["drv_inv_sqrt_n_all"] = 1.0 / math.sqrt(na + 1.0)
    f["drv_shrunk_sigma_L"] = shrunk_sl
    f["drv_shrunk_sigma_R"] = shrunk_sr
    f["drv_shrunk_sigma_all"] = shrunk_sa
    f["micro_floor_proximity"] = 10.0 / max(math.expm1(min(max(w4_td_wmed_guarded, 0.0), 16.5)), 1.0)
    f["starts_at_x_root"] = _num("starts_with_at", 0.0) * _num("is_root", 1.0)
    f["sigma_L_x_anchor"] = shrunk_sl * w4_td_wmed_guarded
    f["anchor_minus_prior"] = log_eb_wmed - prior_lm


def _extract_core_row(
    *,
    draft_ts: float,
    draft_post_id: str | None,
    draft_text: str,
    draft_pt: str,
    draft_media_kind: str,
    draft_media_count: int,
    draft_photo_count: int,
    draft_video_count: int,
    draft_gif_count: int,
    draft_has_media: bool,
    draft_has_link: bool | None,
    draft_link_count: int | None,
    draft_hashtag_count: int | None,
    draft_mention_count: int | None,
    draft_lang: str | None,
    draft_conv_id: str | None,
    draft_in_reply_to: str | None,
    draft_target_followers: float,
    draft_target_is_blue: float,
    draft_target_epoch: float,
    draft_trend_match: bool,
    account_handle: str | None,
    account_followers: float,
    account_following: float,
    account_statuses: float,
    account_listed: float,
    account_is_blue: float,
    account_created_year: float,
    account_bio_len: float,
    # Pre-split strictly causal history (all_ts/all_v strictly t_j <= t_i - 48h; prior_* strictly t_j < t_i)
    settled_all_ts: Sequence[float],
    settled_all_v: Sequence[float],
    settled_same_ts: Sequence[float],
    settled_same_v: Sequence[float],
    settled_same_link: Sequence[int],
    settled_same_media: Sequence[int],
    settled_eng_rates: Sequence[tuple[float, float, float, float, float]],  # (like, rp, rep, qt, bm)
    settled_all_cusum: tuple[float, float],
    settled_same_cusum: tuple[float, float],
    settled_hour_counts: Sequence[int],
    settled_hour_log_sums: Sequence[float],
    prior_any_ts: Sequence[float],
    prior_same_ts: Sequence[float],
    prior_orig_ts: Sequence[float],
    prior_n_unsettled_48h: int,
    prior_pt_counts: tuple[int, int, int],
    prior_conv_count: int,
    prior_conv_first_ts: float,
    prior_lang_mode: str | None,
    prior_fwl_means: Mapping[str, float],
    prior: FollowerBandEBPrior,
    author_lookup: AuthorLookup | None,
) -> dict[str, float]:
    """Single shared mathematical core called by BOTH single-request & batch extractors."""
    nan = float("nan")
    pt_code = POST_TYPE_TO_CODE.get(draft_pt, 0)
    pt_bucket = pt_code if pt_code in (0, 1, 2) else 0

    f: dict[str, float] = {}
    n_same = len(settled_same_v)
    n_all = len(settled_all_v)
    f["n_settled_same"] = float(n_same)
    f["n_settled_all"] = float(n_all)
    f["n_unsettled_48h"] = float(prior_n_unsettled_48h)
    f["log1p_n_settled_same"] = math.log1p(n_same)
    f["log1p_n_settled_all"] = math.log1p(n_all)
    f["has_hist_same_ge5"] = 1.0 if n_same >= 5 else 0.0
    f["has_hist_all_ge5"] = 1.0 if n_all >= 5 else 0.0

    # Tier 1: Settled trajectory & asymmetric dispersion
    all_traj, all_win30, all_wmed30 = _window_trajectory_stats(settled_all_ts, settled_all_v, draft_ts, "all")
    same_traj, same_win30, same_wmed30 = _window_trajectory_stats(settled_same_ts, settled_same_v, draft_ts, "same")
    f.update(all_traj)
    f.update(same_traj)
    f["same_vs_all_log_ratio"] = (
        math.log1p(max(0.0, same_wmed30)) - math.log1p(max(0.0, all_wmed30))
        if (math.isfinite(same_wmed30) and math.isfinite(all_wmed30))
        else nan
    )

    # Empirical Bayes priors
    pr_wm, pr_lm, pr_ls, eb_wm, eb_bt = prior.compute_eb_anchors(
        followers=account_followers,
        pt_code=pt_bucket,
        all_win30=all_win30,
        same_win30=same_win30,
        all_wmed30=all_wmed30,
    )
    f["eb_prior_wmed10"] = pr_wm
    f["eb_prior_logmean"] = pr_lm
    f["eb_prior_logstd"] = pr_ls
    f["eb_wmed10_shrunk"] = eb_wm
    f["eb_by_type_shrunk"] = eb_bt
    f["log1p_eb_wmed10_shrunk"] = math.log1p(max(0.0, eb_wm))
    f["log1p_eb_by_type_shrunk"] = math.log1p(max(0.0, eb_bt))

    # Settled engagement health
    eng_recent = settled_eng_rates[-10:]
    if eng_recent:
        like_r = [r[0] for r in eng_recent if math.isfinite(r[0])]
        rp_r = [r[1] for r in eng_recent if math.isfinite(r[1])]
        rep_r = [r[2] for r in eng_recent if math.isfinite(r[2])]
        tot_r = [sum(x for x in r if math.isfinite(x)) for r in eng_recent if any(math.isfinite(x) for x in r)]
        f["eng_like_rate_mean10"] = sum(like_r) / len(like_r) if like_r else nan
        f["eng_repost_rate_mean10"] = sum(rp_r) / len(rp_r) if rp_r else nan
        f["eng_reply_rate_mean10"] = sum(rep_r) / len(rep_r) if rep_r else nan
        f["eng_total_rate_mean10"] = sum(tot_r) / len(tot_r) if tot_r else nan
        f["coldstart_fav_posterior"] = (sum(like_r) + 0.02) / (len(like_r) + 1.0) if like_r else 0.02
    else:
        f["eng_like_rate_mean10"] = nan
        f["eng_repost_rate_mean10"] = nan
        f["eng_reply_rate_mean10"] = nan
        f["eng_total_rate_mean10"] = nan
        f["coldstart_fav_posterior"] = 0.02

    # Account profile & reciprocity
    f["log1p_followers"] = math.log1p(max(0.0, account_followers)) if math.isfinite(account_followers) else nan
    f["log1p_following"] = math.log1p(max(0.0, account_following)) if math.isfinite(account_following) else nan
    f["log_fol_ratio"] = (
        f["log1p_followers"] - f["log1p_following"]
        if (math.isfinite(account_followers) and math.isfinite(account_following))
        else nan
    )
    f["reciprocity"] = (
        account_followers / max(account_followers + account_following, 1.0)
        if (math.isfinite(account_followers) and math.isfinite(account_following))
        else nan
    )
    f["is_blue"] = account_is_blue
    f["log1p_statuses_count"] = math.log1p(max(0.0, account_statuses)) if math.isfinite(account_statuses) else nan
    f["log1p_listed_count"] = math.log1p(max(0.0, account_listed)) if math.isfinite(account_listed) else nan
    dt_utc = datetime.fromtimestamp(draft_ts, tz=UTC)
    f["account_age_days"] = max(0.0, (dt_utc.year - account_created_year) * 365.25) if math.isfinite(account_created_year) else nan
    f["bio_len"] = account_bio_len
    n_pr_tot = sum(prior_pt_counts)
    f["hist_orig_share"] = prior_pt_counts[0] / n_pr_tot if n_pr_tot > 0 else nan
    f["hist_quote_share"] = prior_pt_counts[1] / n_pr_tot if n_pr_tot > 0 else nan
    f["hist_reply_share"] = prior_pt_counts[2] / n_pr_tot if n_pr_tot > 0 else nan
    f["views_per_follower_all"] = (
        all_wmed30 / max(account_followers, 1.0)
        if (math.isfinite(all_wmed30) and math.isfinite(account_followers))
        else nan
    )

    # Text craft, Flop cliffs & Media (Tier 3)
    txt_f, mentions = _parse_text_features(
        draft_text,
        explicit_link_count=draft_link_count,
        explicit_has_link=draft_has_link,
        explicit_hashtag_count=draft_hashtag_count,
        explicit_mention_count=draft_mention_count,
    )
    f.update(txt_f)

    lang_norm = (draft_lang or "").strip().lower()
    f["is_nonprose_lang"] = 1.0 if lang_norm in NONPROSE_LANGS else 0.0
    f["is_lang_en"] = 1.0 if lang_norm == "en" else (0.0 if lang_norm else nan)
    f["lang_mismatch"] = (
        1.0 if (lang_norm and prior_lang_mode and lang_norm != prior_lang_mode) else 0.0
        if (lang_norm and prior_lang_mode)
        else 0.0
    )

    mk = (draft_media_kind or "none").lower()
    f["media_kind_id"] = float(MEDIA_KIND_TO_ID.get(mk, 0))
    has_med = bool(draft_has_media or draft_media_count > 0 or mk != "none")
    f["has_media"] = 1.0 if has_med else 0.0
    f["media_count"] = float(max(draft_media_count, 1 if has_med else 0))
    f["photo_count"] = float(draft_photo_count)
    f["video_count"] = float(draft_video_count)
    f["gif_count"] = float(draft_gif_count)
    f["is_photo"] = 1.0 if (mk == "photo" or draft_photo_count > 0) else 0.0
    f["is_multi_photo"] = 1.0 if draft_photo_count >= 2 else 0.0
    f["is_video"] = 1.0 if (mk == "video" or draft_video_count > 0) else 0.0
    f["is_gif"] = 1.0 if (mk == "gif" or draft_gif_count > 0) else 0.0
    f["trend_match"] = 1.0 if draft_trend_match else 0.0

    # Tier 2: X-Algorithm Physics, Thread Cliffs, Snowflake Conv Age, Parent Enrichment
    is_root, conv_age_sec, _, _ = compute_is_root_and_conv_age(draft_post_id, draft_conv_id, draft_ts)
    if not math.isfinite(conv_age_sec) and math.isfinite(draft_target_epoch):
        conv_age_sec = max(0.0, draft_ts - draft_target_epoch)
    if not math.isfinite(is_root):
        is_root = 0.0 if draft_pt in ("reply", "thread_continuation") else 1.0

    acc_h = (account_handle or "").strip().lower().lstrip("@")
    rep_h = (draft_in_reply_to or "").strip().lower().lstrip("@")
    is_self_reply = 1.0 if (acc_h and rep_h and acc_h == rep_h) else (1.0 if draft_pt == "thread_continuation" else 0.0)
    thread_pos = float(prior_conv_count + 1) if (prior_conv_count > 0 or is_self_reply > 0.5) else (2.0 if draft_pt == "thread_continuation" else 1.0)
    is_thread_cont = 1.0 if (thread_pos >= 2.0 and (is_self_reply > 0.5 or prior_conv_count > 0 or draft_pt == "thread_continuation")) else 0.0

    f["post_type_id"] = float(pt_bucket)
    f["is_original"] = 1.0 if pt_bucket == 0 else 0.0
    f["is_quote"] = 1.0 if pt_bucket == 1 else 0.0
    f["is_reply"] = 1.0 if pt_bucket == 2 else 0.0
    f["is_root"] = is_root
    f["is_self_reply"] = is_self_reply
    f["author_thread_pos"] = thread_pos
    f["log1p_author_thread_pos"] = math.log1p(thread_pos)
    f["is_thread_cont"] = is_thread_cont
    f["conv_age_sec"] = conv_age_sec
    f["log1p_conv_age_sec"] = math.log1p(max(0.0, conv_age_sec)) if math.isfinite(conv_age_sec) else nan
    f["is_fast_reply_5m"] = 1.0 if (math.isfinite(conv_age_sec) and conv_age_sec <= 300.0 and pt_bucket == 2) else 0.0
    f["is_late_reply_6h"] = 1.0 if (math.isfinite(conv_age_sec) and conv_age_sec >= 21600.0 and pt_bucket == 2) else 0.0
    f["log1p_time_since_conv_first"] = (
        math.log1p(max(0.0, draft_ts - prior_conv_first_ts)) if math.isfinite(prior_conv_first_ts) else nan
    )

    # Parent & mention followers enrichment (live target context wins over static lookup)
    par_fol = draft_target_followers
    par_blue = draft_target_is_blue
    if not math.isfinite(par_fol) and author_lookup is not None and rep_h:
        hit = author_lookup.lookup(rep_h)
        if hit is not None:
            par_fol, par_blue = hit[0], hit[1]
    lp_fol = math.log1p(max(0.0, par_fol)) if math.isfinite(par_fol) else nan
    f["parent_matched"] = 1.0 if math.isfinite(par_fol) else 0.0
    f["log1p_parent_followers"] = lp_fol
    f["parent_is_blue"] = par_blue
    f["is_blue_x_log_parent_fol"] = (
        account_is_blue * lp_fol if (math.isfinite(account_is_blue) and math.isfinite(lp_fol)) else nan
    )
    f["is_blue_x_parent_speed"] = (
        account_is_blue * lp_fol / (1.0 + max(0.0, f["log1p_conv_age_sec"]))
        if (math.isfinite(account_is_blue) and math.isfinite(lp_fol) and math.isfinite(f["log1p_conv_age_sec"]))
        else nan
    )

    max_m_fol = nan
    if author_lookup is not None and mentions:
        vals_m = [author_lookup.lookup(m)[0] for m in mentions if author_lookup.lookup(m) is not None]
        if vals_m:
            max_m_fol = max(vals_m)
    f["log1p_max_mention_followers"] = math.log1p(max(0.0, max_m_fol)) if math.isfinite(max_m_fol) else nan

    # 48h Author Diversity Cadence (strictly t_j < t_i, ZERO outcomes read!)
    dt_any = (draft_ts - prior_any_ts[-1]) if prior_any_ts else nan
    dt_same = (draft_ts - prior_same_ts[-1]) if prior_same_ts else nan
    f["log1p_dt_prev_any"] = math.log1p(max(0.0, dt_any)) if math.isfinite(dt_any) else nan
    f["log1p_dt_prev_same"] = math.log1p(max(0.0, dt_same)) if math.isfinite(dt_same) else nan
    f["is_burst_5m"] = 1.0 if (math.isfinite(dt_any) and dt_any <= 300.0) else 0.0
    f["is_burst_30m"] = 1.0 if (math.isfinite(dt_any) and dt_any <= 1800.0) else 0.0

    def _count_since(ts_seq: Sequence[float], cutoff: float) -> int:
        return len(ts_seq) - bisect.bisect_left(ts_seq, cutoff)

    k1h = _count_since(prior_any_ts, draft_ts - 3600.0)
    k6h = _count_since(prior_any_ts, draft_ts - 21600.0)
    k24h = _count_since(prior_any_ts, draft_ts - 86400.0)
    k48h = _count_since(prior_any_ts, draft_ts - SETTLEMENT_GAP_SECONDS)
    k_orig_48h = _count_since(prior_orig_ts, draft_ts - SETTLEMENT_GAP_SECONDS)
    k_same_48h = _count_since(prior_same_ts, draft_ts - SETTLEMENT_GAP_SECONDS)
    k7d = _count_since(prior_any_ts, draft_ts - 7.0 * 86400.0)
    f["k_any_1h"] = float(k1h)
    f["k_any_6h"] = float(k6h)
    f["k_any_24h"] = float(k24h)
    f["k_any_48h"] = float(k48h)
    f["k_orig_48h"] = float(k_orig_48h)
    f["k_same_48h"] = float(k_same_48h)
    f["x_diversity_mult"] = 0.75 * (0.5 ** min(k_orig_48h if pt_bucket == 0 else k_same_48h, 12)) + 0.25
    f["posts_last_7d"] = float(k7d)
    f["cadence_ratio_24h_vs_7d"] = k24h / max(k7d / 7.0, 0.25)

    # Circadian & author-relative timing
    hr = float(dt_utc.hour)
    dow = float(dt_utc.weekday())
    f["hour_sin"] = math.sin(2.0 * math.pi * hr / 24.0)
    f["hour_cos"] = math.cos(2.0 * math.pi * hr / 24.0)
    f["dow_sin"] = math.sin(2.0 * math.pi * dow / 7.0)
    f["dow_cos"] = math.cos(2.0 * math.pi * dow / 7.0)
    f["is_weekend"] = 1.0 if dow >= 5.0 else 0.0

    tot_hc = sum(settled_hour_counts)
    if tot_hc >= 3:
        peak_hr = max(range(24), key=lambda h: settled_hour_counts[h])
        d_hr = abs(hr - peak_hr)
        f["hour_dist_from_author_peak"] = min(d_hr, 24.0 - d_hr)
        hr_i = int(hr)
        global_h_mean = sum(settled_hour_log_sums) / tot_hc
        f["author_hour_hist_lift"] = (settled_hour_log_sums[hr_i] + 2.0 * global_h_mean) / (settled_hour_counts[hr_i] + 2.0) - global_h_mean
    else:
        f["hour_dist_from_author_peak"] = nan
        f["author_hour_hist_lift"] = nan

    # W4-A + W4-B Regime-Shift & Format-Matched History
    k_all_21 = compute_21_regime_stats(settled_all_ts, settled_all_v, draft_ts, settled_all_cusum[0], settled_all_cusum[1])
    k_same_21 = compute_21_regime_stats(settled_same_ts, settled_same_v, draft_ts, settled_same_cusum[0], settled_same_cusum[1])
    same_med30 = f["same_med_last30"]
    fmt_link_3 = compute_format_matched_stats(
        settled_same_ts, settled_same_v, settled_same_link, int(f["has_external_link"] > 0.5), draft_ts, same_med30
    )
    fmt_media_3 = compute_format_matched_stats(
        settled_same_ts, settled_same_v, settled_same_media, int(f["has_media"] > 0.5), draft_ts, same_med30
    )
    k48 = k_all_21 + k_same_21 + fmt_link_3 + fmt_media_3
    for col_name, val in zip(W4_KERNEL_COLS, k48, strict=True):
        f[col_name] = float(np.float32(val))

    # Preliminary shrunk sigma_L for W4 derived interaction
    a_sl_t = f["all_sigma_L"] if math.isfinite(f["all_sigma_L"]) else (min(max(pr_ls, 0.4), 2.0) * 0.75)
    s_sl_t = f["same_sigma_L"] if math.isfinite(f["same_sigma_L"]) else a_sl_t
    shrunk_sl_t = (n_same * s_sl_t + 4.0 * ((n_all * a_sl_t + 4.0 * (min(max(pr_ls, 0.4), 2.0) * 0.75)) / (n_all + 4.0))) / (n_same + 4.0)

    f.update(
        compute_w4_derived_dict(
            k48,
            n_settled_same=float(n_same),
            n_settled_all=float(n_all),
            prior_logmean=pr_lm,
            prior_wmed10=pr_wm,
            has_fol=math.isfinite(account_followers),
            same_log_wmed30=f["same_log_wmed10_last30"],
            all_log_wmed30=f["all_log_wmed10_last30"],
            shrunk_sigma_l=shrunk_sl_t,
        )
    )

    # Tier 4: FWL Strictly Causal Account-Relative Centering (x_i - causal_past_mean_u(x))
    for col in FWL_COLS:
        xv = f.get(col, nan)
        pm = prior_fwl_means.get(col, nan)
        f[f"fwl_delta_{col}"] = (xv - pm) if (math.isfinite(xv) and math.isfinite(pm)) else nan

    _compute_derived_and_interactions(f)
    return {k: float(np.float32(v)) for k, v in f.items()}


def _resolve_draft_media(req: PredictionRequest) -> tuple[str, int, int, int, int, bool]:
    d = req.draft
    p_cnt = d.photo_count or 0
    v_cnt = d.video_count or 0
    g_cnt = d.gif_count or 0
    if d.media:
        p_cnt = max(p_cnt, sum(1 for m in d.media if m.kind == "photo"))
        v_cnt = max(v_cnt, sum(1 for m in d.media if m.kind == "video"))
        g_cnt = max(g_cnt, sum(1 for m in d.media if m.kind == "gif"))
    mk = d.media_kind
    if mk is None:
        if v_cnt > 0:
            mk = "video"
        elif g_cnt > 0:
            mk = "gif"
        elif p_cnt > 0 or d.has_media:
            mk = "photo"
        else:
            mk = "none"
    if mk == "photo" and p_cnt == 0:
        p_cnt = 1
    elif mk == "video" and v_cnt == 0:
        v_cnt = 1
    elif mk == "gif" and g_cnt == 0:
        g_cnt = 1
    has_m = bool(d.has_media or mk != "none" or (d.media_count or 0) > 0 or len(d.media) > 0)
    m_cnt = max(d.media_count or 0, p_cnt + v_cnt + g_cnt, 1 if has_m else 0)
    return mk, m_cnt, p_cnt, v_cnt, g_cnt, has_m


def extract_features_single(
    req: PredictionRequest,
    *,
    prior: FollowerBandEBPrior | None = None,
    author_lookup: AuthorLookup | None = None,
) -> dict[str, float]:
    """Extract all leak-free `t=0` features for a single `PredictionRequest` (`< 2 ms`).

    Enforces strict 48h settlement gap directly inside this function:
    - Any historical post with `t_j >= t_i` is ignored completely.
    - Any historical post with `t_j > t_i - 48h` OR `is_settled_48h is False` has its views
      and engagement metrics hard-ignored while keeping timestamps/text/media for cadence/FWL.
    """
    pr = prior if prior is not None else FollowerBandEBPrior()
    d = req.draft
    acc = req.account
    draft_ts = parse_epoch(d.created_at_epoch, d.scheduled_at_utc)
    draft_pt = str(d.post_type)
    draft_pt_bucket = POST_TYPE_TO_CODE.get(draft_pt, 0)
    if draft_pt_bucket not in (0, 1, 2):
        draft_pt_bucket = 0

    _, _, _, draft_canon_cid = compute_is_root_and_conv_age(d.post_id, d.conversation_id, draft_ts)

    # Sort strictly prior historical posts chronologically (`t_j < t_i`)
    prior_items: list[tuple[float, int, Any]] = []
    for idx_h, h in enumerate(req.history):
        if h.is_repost_of_other:
            continue
        t_j = parse_epoch(h.created_at_epoch, h.created_at_utc, default=draft_ts - 3.0 * 86400.0)
        if t_j < draft_ts:
            prior_items.append((t_j, idx_h, h))
    prior_items.sort(key=lambda x: (x[0], x[1]))

    settled_all_ts: list[float] = []
    settled_all_v: list[float] = []
    settled_same_ts: list[float] = []
    settled_same_v: list[float] = []
    settled_same_link: list[int] = []
    settled_same_media: list[int] = []
    settled_eng: list[tuple[float, float, float, float, float]] = []
    cusum_all = CusumTracker()
    cusum_same = CusumTracker()
    hour_cnts = [0] * 24
    hour_lsums = [0.0] * 24

    prior_any_ts: list[float] = []
    prior_same_ts: list[float] = []
    prior_orig_ts: list[float] = []
    n_unsettled_48h = 0
    pt_counts = [0, 0, 0]
    conv_count = 0
    conv_first_ts = float("nan")
    lang_counter: Counter[str] = Counter()
    fwl_sums: dict[str, float] = defaultdict(float)
    fwl_cnts: dict[str, int] = defaultdict(int)

    for t_j, _, h in prior_items:
        h_pt = POST_TYPE_TO_CODE.get(str(h.post_type), 0)
        h_bucket = h_pt if h_pt in (0, 1, 2) else 0
        pt_counts[h_bucket] += 1

        # Unsettled vs settled check (STRICT 48h settlement gap!)
        is_settled = (t_j <= draft_ts - SETTLEMENT_GAP_SECONDS + 1e-6) and (h.is_settled_48h is not False)
        if not is_settled:
            n_unsettled_48h += 1

        # Causal text/format stats for FWL & format-matched history (NEVER reads outcomes!)
        h_txt, _ = _parse_text_features(
            h.text,
            explicit_link_count=h.link_count,
            explicit_has_link=h.has_external_link,
            explicit_hashtag_count=h.hashtag_count,
            explicit_mention_count=h.mention_count,
        )
        h_mk = (h.media_kind or "none").lower()
        h_has_med = bool(h.has_media or h.media_count > 0 or h_mk != "none")
        h_is_vid = 1.0 if (h_mk == "video" or (h.video_count or 0) > 0) else 0.0
        h_is_root, _, _, h_canon_cid = compute_is_root_and_conv_age(h.post_id, h.conversation_id, t_j)
        if not math.isfinite(h_is_root):
            h_is_root = 0.0 if h_bucket == 2 else 1.0

        # Cadence for FWL BEFORE appending current historical post
        h_k_orig_48 = len(prior_orig_ts) - bisect.bisect_left(prior_orig_ts, t_j - SETTLEMENT_GAP_SECONDS)
        h_dt_same = math.log1p(max(0.0, t_j - prior_same_ts[-1])) if (h_bucket == draft_pt_bucket and prior_same_ts) else float("nan")
        fwl_vals = {
            "clean_chars": h_txt["clean_chars"],
            "word_count": h_txt["word_count"],
            "mention_count": h_txt["mention_count"],
            "starts_with_at": h_txt["starts_with_at"],
            "hashtag_count": h_txt["hashtag_count"],
            "link_count": h_txt["link_count"],
            "has_media": 1.0 if h_has_med else 0.0,
            "is_video": h_is_vid,
            "k_orig_48h": float(h_k_orig_48),
            "log1p_dt_prev_same": h_dt_same,
            "is_reply": 1.0 if h_bucket == 2 else 0.0,
            "is_quote": 1.0 if h_bucket == 1 else 0.0,
            "is_root": h_is_root,
        }
        for col, fv in fwl_vals.items():
            if math.isfinite(fv):
                fwl_sums[col] += fv
                fwl_cnts[col] += 1

        prior_any_ts.append(t_j)
        if h_bucket == draft_pt_bucket:
            prior_same_ts.append(t_j)
        if h_bucket == 0:
            prior_orig_ts.append(t_j)

        if draft_canon_cid and h_canon_cid and h_canon_cid == draft_canon_cid:
            conv_count += 1
            if not math.isfinite(conv_first_ts):
                conv_first_ts = t_j
        if h.lang:
            ln = h.lang.strip().lower()
            if ln and ln not in NONPROSE_LANGS:
                lang_counter[ln] += 1

        # Outcomes ONLY when strictly settled!
        if is_settled and h.views is not None and math.isfinite(float(h.views)) and float(h.views) >= 0.0:
            v = float(h.views)
            settled_all_ts.append(t_j)
            settled_all_v.append(v)
            cusum_all.update(v)
            hr_j = datetime.fromtimestamp(t_j, tz=UTC).hour
            hour_cnts[hr_j] += 1
            hour_lsums[hr_j] += math.log1p(v)
            denom_v = max(v, 10.0)
            settled_eng.append((
                float(h.likes) / denom_v if h.likes is not None and math.isfinite(float(h.likes)) else float("nan"),
                float(h.reposts) / denom_v if h.reposts is not None and math.isfinite(float(h.reposts)) else float("nan"),
                float(h.replies) / denom_v if h.replies is not None and math.isfinite(float(h.replies)) else float("nan"),
                float(h.quotes) / denom_v if h.quotes is not None and math.isfinite(float(h.quotes)) else float("nan"),
                float(h.bookmarks) / denom_v if h.bookmarks is not None and math.isfinite(float(h.bookmarks)) else float("nan"),
            ))
            if h_bucket == draft_pt_bucket:
                settled_same_ts.append(t_j)
                settled_same_v.append(v)
                settled_same_link.append(1 if h_txt["has_external_link"] > 0.5 else 0)
                settled_same_media.append(1 if h_has_med else 0)
                cusum_same.update(v)

    prior_lang_mode = lang_counter.most_common(1)[0][0] if lang_counter else None
    fwl_means = {c: (fwl_sums[c] / fwl_cnts[c]) for c in FWL_COLS if fwl_cnts[c] > 0}

    # Resolve target context (reply_target or quote_target)
    target = d.reply_target or d.quote_target
    tgt_fol = float(target.author_followers) if (target and target.author_followers is not None) else float("nan")
    tgt_blue = (1.0 if target.author_is_blue else 0.0) if (target and target.author_is_blue is not None) else float("nan")
    tgt_ep = parse_epoch(target.created_at_epoch, target.created_at_utc, default=float("nan")) if target else float("nan")
    in_rep = d.in_reply_to_screen_name or (target.author_handle if target else None)

    mk, m_cnt, p_cnt, v_cnt, g_cnt, has_m = _resolve_draft_media(req)
    trend = bool(d.trend_match or (req.context and req.context.trend_match))

    return _extract_core_row(
        draft_ts=draft_ts,
        draft_post_id=d.post_id,
        draft_text=d.text,
        draft_pt=draft_pt,
        draft_media_kind=mk,
        draft_media_count=m_cnt,
        draft_photo_count=p_cnt,
        draft_video_count=v_cnt,
        draft_gif_count=g_cnt,
        draft_has_media=has_m,
        draft_has_link=d.has_external_link,
        draft_link_count=d.link_count,
        draft_hashtag_count=d.hashtag_count,
        draft_mention_count=d.mention_count,
        draft_lang=d.lang,
        draft_conv_id=d.conversation_id,
        draft_in_reply_to=in_rep,
        draft_target_followers=tgt_fol,
        draft_target_is_blue=tgt_blue,
        draft_target_epoch=tgt_ep,
        draft_trend_match=trend,
        account_handle=acc.handle,
        account_followers=float(acc.followers_count) if acc.followers_count is not None else float("nan"),
        account_following=float(acc.following_count) if acc.following_count is not None else float("nan"),
        account_statuses=float(acc.statuses_count) if acc.statuses_count is not None else float("nan"),
        account_listed=float(acc.listed_count) if acc.listed_count is not None else float("nan"),
        account_is_blue=(1.0 if acc.is_blue else 0.0) if acc.is_blue is not None else float("nan"),
        account_created_year=float(acc.user_created_year) if acc.user_created_year is not None else float("nan"),
        account_bio_len=float(len(acc.bio)) if acc.bio is not None else float("nan"),
        settled_all_ts=settled_all_ts,
        settled_all_v=settled_all_v,
        settled_same_ts=settled_same_ts,
        settled_same_v=settled_same_v,
        settled_same_link=settled_same_link,
        settled_same_media=settled_same_media,
        settled_eng_rates=settled_eng,
        settled_all_cusum=(cusum_all.cusum_down, cusum_all.cusum_up),
        settled_same_cusum=(cusum_same.cusum_down, cusum_same.cusum_up),
        settled_hour_counts=hour_cnts,
        settled_hour_log_sums=hour_lsums,
        prior_any_ts=prior_any_ts,
        prior_same_ts=prior_same_ts,
        prior_orig_ts=prior_orig_ts,
        prior_n_unsettled_48h=n_unsettled_48h,
        prior_pt_counts=(pt_counts[0], pt_counts[1], pt_counts[2]),
        prior_conv_count=conv_count,
        prior_conv_first_ts=conv_first_ts,
        prior_lang_mode=prior_lang_mode,
        prior_fwl_means=fwl_means,
        prior=pr,
        author_lookup=author_lookup,
    )


def compute_causal_bounds(posts_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(acct_start, settled_end, strict_prior_end)` on sorted `posts_df`."""
    n = len(posts_df)
    acct_start = np.empty(n, dtype=np.int32)
    settled_end = np.empty(n, dtype=np.int32)
    strict_prior_end = np.empty(n, dtype=np.int32)
    if n == 0:
        return acct_start, settled_end, strict_prior_end

    acc = posts_df["account_id"].to_numpy()
    ts = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
    bounds = np.flatnonzero(acc[1:] != acc[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    if len(starts) != len(np.unique(acc)):
        raise ValueError("posts_df must be sorted contiguously by (account_id, created_at_epoch)")

    for s, e in zip(starts, ends, strict=True):
        t = ts[s:e]
        acct_start[s:e] = s
        p_rel = np.searchsorted(t, t, side="left")
        strict_prior_end[s:e] = s + p_rel
        s_rel = np.searchsorted(t, t - SETTLEMENT_GAP_SECONDS, side="right")
        settled_end[s:e] = s + np.minimum(s_rel, p_rel)
    return acct_start, settled_end, strict_prior_end


def extract_features_batch(
    posts_df: pd.DataFrame,
    *,
    accounts_df: pd.DataFrame | None = None,
    prior: FollowerBandEBPrior | None = None,
    fold_priors: Mapping[int, FollowerBandEBPrior] | None = None,
    author_lookup: AuthorLookup | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Fast O(N) strictly causal single-pass batch extractor with exact single-post parity."""
    n = len(posts_df)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32), []

    acct_start, settled_end, strict_prior_end = compute_causal_bounds(posts_df)
    acc_map: dict[str, dict[str, Any]] = {}
    if accounts_df is not None:
        for r in accounts_df.to_dict("records"):
            acc_map[str(r["account_id"])] = r

    # Pre-extract raw columns as fast Python lists
    col_get = posts_df.__getitem__
    acc_ids = posts_df["account_id"].astype(str).tolist()
    post_ids = posts_df["post_id"].astype(str).tolist() if "post_id" in posts_df.columns else [None] * n
    ts_arr = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
    views_arr = pd.to_numeric(posts_df["views"], errors="coerce").to_numpy(dtype=np.float64) if "views" in posts_df.columns else np.full(n, np.nan)
    texts = posts_df["text"].fillna("").astype(str).tolist() if "text" in posts_df.columns else [""] * n
    pts = posts_df["post_type"].fillna("original").astype(str).tolist() if "post_type" in posts_df.columns else ["original"] * n
    mks = posts_df["media_kind"].fillna("none").astype(str).tolist() if "media_kind" in posts_df.columns else ["none"] * n
    mcnts = pd.to_numeric(posts_df["media_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int32) if "media_count" in posts_df.columns else np.zeros(n, dtype=np.int32)
    pcnts = pd.to_numeric(posts_df["photo_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int32) if "photo_count" in posts_df.columns else np.zeros(n, dtype=np.int32)
    vcnts = pd.to_numeric(posts_df["video_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int32) if "video_count" in posts_df.columns else np.zeros(n, dtype=np.int32)
    gcnts = pd.to_numeric(posts_df["gif_count"], errors="coerce").fillna(0).to_numpy(dtype=np.int32) if "gif_count" in posts_df.columns else np.zeros(n, dtype=np.int32)
    has_meds = posts_df["has_media"].fillna(False).to_numpy(dtype=bool) if "has_media" in posts_df.columns else np.zeros(n, dtype=bool)
    has_lnks = posts_df["has_external_link"].tolist() if "has_external_link" in posts_df.columns else [None] * n
    lnk_cnts = posts_df["link_count"].tolist() if "link_count" in posts_df.columns else [None] * n
    hsh_cnts = posts_df["hashtag_count"].tolist() if "hashtag_count" in posts_df.columns else [None] * n
    mnt_cnts = posts_df["mention_count"].tolist() if "mention_count" in posts_df.columns else [None] * n
    langs = posts_df["lang"].tolist() if "lang" in posts_df.columns else [None] * n
    cids = posts_df["conversation_id"].tolist() if "conversation_id" in posts_df.columns else [None] * n
    in_reps = posts_df["in_reply_to_screen_name"].tolist() if "in_reply_to_screen_name" in posts_df.columns else [None] * n
    folds = posts_df["fold"].to_numpy(dtype=np.int32) if "fold" in posts_df.columns else np.zeros(n, dtype=np.int32)
    fol_col = pd.to_numeric(col_get("followers_count"), errors="coerce").to_numpy(dtype=np.float64) if "followers_count" in posts_df.columns else np.full(n, np.nan)

    def _opt_num_col(name: str) -> np.ndarray:
        return pd.to_numeric(posts_df[name], errors="coerce").to_numpy(dtype=np.float64) if name in posts_df.columns else np.full(n, np.nan)

    likes_arr, rp_arr, rep_arr, qt_arr, bm_arr = (
        _opt_num_col("likes"), _opt_num_col("reposts"), _opt_num_col("replies"), _opt_num_col("quotes"), _opt_num_col("bookmarks")
    )

    def _safe_f(val: Any) -> float:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return float("nan")
        try:
            fv = float(val)
            return fv if math.isfinite(fv) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    def _opt_int(val: Any) -> int | None:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    def _opt_bool(val: Any) -> bool | None:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return None
        return bool(val)

    default_prior = prior if prior is not None else FollowerBandEBPrior()
    bounds = np.flatnonzero(acct_start[1:] != acct_start[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))

    feat_names: list[str] | None = None
    X_out: np.ndarray | None = None

    for s, e in zip(starts, ends, strict=True):
        acc_id = acc_ids[s]
        acc_info = acc_map.get(acc_id, {})
        acc_handle = acc_info.get("handle")
        acc_fng = _safe_f(acc_info.get("following_count"))
        acc_st = _safe_f(acc_info.get("statuses_count"))
        acc_ls = _safe_f(acc_info.get("listed_count"))
        acc_bl = 1.0 if acc_info.get("is_blue") is True else (0.0 if acc_info.get("is_blue") is False else _safe_f(acc_info.get("is_blue")))
        acc_yr = _safe_f(acc_info.get("user_created_year"))
        bio_s = acc_info.get("bio")
        acc_bio_len = float(len(str(bio_s))) if (bio_s is not None and not (isinstance(bio_s, float) and math.isnan(bio_s))) else float("nan")

        # Per-account incremental state
        s_all_ts: list[float] = []
        s_all_v: list[float] = []
        s_pt_ts: list[list[float]] = [[], [], []]
        s_pt_v: list[list[float]] = [[], [], []]
        s_pt_lnk: list[list[int]] = [[], [], []]
        s_pt_med: list[list[int]] = [[], [], []]
        s_eng: list[tuple[float, float, float, float, float]] = []
        c_all = CusumTracker()
        c_pt = [CusumTracker(), CusumTracker(), CusumTracker()]
        hr_cnts = [0] * 24
        hr_lsums = [0.0] * 24

        p_any_ts: list[float] = []
        p_pt_ts: list[list[float]] = [[], [], []]
        pt_cnts = [0, 0, 0]
        conv_cnts: dict[str, int] = defaultdict(int)
        conv_first: dict[str, float] = {}
        lang_cnt: Counter[str] = Counter()
        fwl_sums: dict[str, float] = defaultdict(float)
        fwl_cnts: dict[str, int] = defaultdict(int)

        # Pre-parse lightweight text flags for rows in this account block as pointers advance
        parsed_cache: dict[int, tuple[dict[str, float], bool, float, str | None]] = {}

        def _get_parsed(
            idx: int,
            cache: dict[int, tuple[dict[str, float], bool, float, str | None]] = parsed_cache,
        ) -> tuple[dict[str, float], bool, float, str | None]:
            if idx not in cache:
                tf, _ = _parse_text_features(
                    texts[idx],
                    explicit_link_count=_opt_int(lnk_cnts[idx]),
                    explicit_has_link=_opt_bool(has_lnks[idx]),
                    explicit_hashtag_count=_opt_int(hsh_cnts[idx]),
                    explicit_mention_count=_opt_int(mnt_cnts[idx]),
                )
                hm = bool(has_meds[idx] or mcnts[idx] > 0 or mks[idx].lower() != "none")
                ir, _, _, ccid = compute_is_root_and_conv_age(post_ids[idx], cids[idx], float(ts_arr[idx]))
                if not math.isfinite(ir):
                    ir = 0.0 if POST_TYPE_TO_CODE.get(pts[idx], 0) == 2 else 1.0
                cache[idx] = (tf, hm, ir, ccid)
            return cache[idx]

        ptr_s = int(s)
        ptr_p = int(s)

        for i in range(int(s), int(e)):
            se_i = int(settled_end[i])
            pe_i = int(strict_prior_end[i])

            while ptr_s < se_i:
                v = float(views_arr[ptr_s])
                if math.isfinite(v) and v >= 0.0:
                    t_j = float(ts_arr[ptr_s])
                    hb = POST_TYPE_TO_CODE.get(pts[ptr_s], 0)
                    hb = hb if hb in (0, 1, 2) else 0
                    tf_j, hm_j, _, _ = _get_parsed(ptr_s)
                    s_all_ts.append(t_j)
                    s_all_v.append(v)
                    c_all.update(v)
                    hr_j = datetime.fromtimestamp(t_j, tz=UTC).hour
                    hr_cnts[hr_j] += 1
                    hr_lsums[hr_j] += math.log1p(v)
                    dv = max(v, 10.0)
                    s_eng.append((
                        likes_arr[ptr_s] / dv if math.isfinite(likes_arr[ptr_s]) else float("nan"),
                        rp_arr[ptr_s] / dv if math.isfinite(rp_arr[ptr_s]) else float("nan"),
                        rep_arr[ptr_s] / dv if math.isfinite(rep_arr[ptr_s]) else float("nan"),
                        qt_arr[ptr_s] / dv if math.isfinite(qt_arr[ptr_s]) else float("nan"),
                        bm_arr[ptr_s] / dv if math.isfinite(bm_arr[ptr_s]) else float("nan"),
                    ))
                    s_pt_ts[hb].append(t_j)
                    s_pt_v[hb].append(v)
                    s_pt_lnk[hb].append(1 if tf_j["has_external_link"] > 0.5 else 0)
                    s_pt_med[hb].append(1 if hm_j else 0)
                    c_pt[hb].update(v)
                ptr_s += 1

            while ptr_p < pe_i:
                t_j = float(ts_arr[ptr_p])
                hb = POST_TYPE_TO_CODE.get(pts[ptr_p], 0)
                hb = hb if hb in (0, 1, 2) else 0
                tf_j, hm_j, ir_j, ccid_j = _get_parsed(ptr_p)
                pt_cnts[hb] += 1
                k_o48 = len(p_pt_ts[0]) - bisect.bisect_left(p_pt_ts[0], t_j - SETTLEMENT_GAP_SECONDS)
                dt_s = math.log1p(max(0.0, t_j - p_pt_ts[hb][-1])) if p_pt_ts[hb] else float("nan")
                fv_map = {
                    "clean_chars": tf_j["clean_chars"],
                    "word_count": tf_j["word_count"],
                    "mention_count": tf_j["mention_count"],
                    "starts_with_at": tf_j["starts_with_at"],
                    "hashtag_count": tf_j["hashtag_count"],
                    "link_count": tf_j["link_count"],
                    "has_media": 1.0 if hm_j else 0.0,
                    "is_video": 1.0 if (mks[ptr_p].lower() == "video" or vcnts[ptr_p] > 0) else 0.0,
                    "k_orig_48h": float(k_o48),
                    "log1p_dt_prev_same": dt_s,
                    "is_reply": 1.0 if hb == 2 else 0.0,
                    "is_quote": 1.0 if hb == 1 else 0.0,
                    "is_root": ir_j,
                }
                for col, fv in fv_map.items():
                    if math.isfinite(fv):
                        fwl_sums[col] += fv
                        fwl_cnts[col] += 1
                p_any_ts.append(t_j)
                p_pt_ts[hb].append(t_j)
                if ccid_j:
                    conv_cnts[ccid_j] += 1
                    if ccid_j not in conv_first:
                        conv_first[ccid_j] = t_j
                lg_j = langs[ptr_p]
                if isinstance(lg_j, str) and lg_j.strip():
                    ln = lg_j.strip().lower()
                    if ln not in NONPROSE_LANGS:
                        lang_cnt[ln] += 1
                ptr_p += 1

            # Extract row i strictly causally
            pr_use = fold_priors.get(int(folds[i]), default_prior) if fold_priors is not None else default_prior
            pt_i = POST_TYPE_TO_CODE.get(pts[i], 0)
            pb_i = pt_i if pt_i in (0, 1, 2) else 0
            _, _, _, ccid_i = _get_parsed(i)
            fol_i = float(fol_col[i]) if math.isfinite(fol_col[i]) else _safe_f(acc_info.get("followers_count"))
            lg_mode = lang_cnt.most_common(1)[0][0] if lang_cnt else None
            fwl_m = {c: (fwl_sums[c] / fwl_cnts[c]) for c in FWL_COLS if fwl_cnts[c] > 0}
            row_f = _extract_core_row(
                draft_ts=float(ts_arr[i]),
                draft_post_id=post_ids[i],
                draft_text=texts[i],
                draft_pt=pts[i],
                draft_media_kind=mks[i],
                draft_media_count=int(mcnts[i]),
                draft_photo_count=int(pcnts[i]),
                draft_video_count=int(vcnts[i]),
                draft_gif_count=int(gcnts[i]),
                draft_has_media=bool(has_meds[i]),
                draft_has_link=_opt_bool(has_lnks[i]),
                draft_link_count=_opt_int(lnk_cnts[i]),
                draft_hashtag_count=_opt_int(hsh_cnts[i]),
                draft_mention_count=_opt_int(mnt_cnts[i]),
                draft_lang=str(langs[i]) if isinstance(langs[i], str) else None,
                draft_conv_id=str(cids[i]) if (cids[i] is not None and not (isinstance(cids[i], float) and math.isnan(cids[i]))) else None,
                draft_in_reply_to=str(in_reps[i]) if isinstance(in_reps[i], str) else None,
                draft_target_followers=float("nan"),
                draft_target_is_blue=float("nan"),
                draft_target_epoch=float("nan"),
                draft_trend_match=False,
                account_handle=str(acc_handle) if isinstance(acc_handle, str) else None,
                account_followers=fol_i,
                account_following=acc_fng,
                account_statuses=acc_st,
                account_listed=acc_ls,
                account_is_blue=acc_bl,
                account_created_year=acc_yr,
                account_bio_len=acc_bio_len,
                settled_all_ts=s_all_ts,
                settled_all_v=s_all_v,
                settled_same_ts=s_pt_ts[pb_i],
                settled_same_v=s_pt_v[pb_i],
                settled_same_link=s_pt_lnk[pb_i],
                settled_same_media=s_pt_med[pb_i],
                settled_eng_rates=s_eng,
                settled_all_cusum=(c_all.cusum_down, c_all.cusum_up),
                settled_same_cusum=(c_pt[pb_i].cusum_down, c_pt[pb_i].cusum_up),
                settled_hour_counts=hr_cnts,
                settled_hour_log_sums=hr_lsums,
                prior_any_ts=p_any_ts,
                prior_same_ts=p_pt_ts[pb_i],
                prior_orig_ts=p_pt_ts[0],
                prior_n_unsettled_48h=max(0, pe_i - se_i),
                prior_pt_counts=(pt_cnts[0], pt_cnts[1], pt_cnts[2]),
                prior_conv_count=conv_cnts.get(ccid_i, 0) if ccid_i else 0,
                prior_conv_first_ts=conv_first.get(ccid_i, float("nan")) if ccid_i else float("nan"),
                prior_lang_mode=lg_mode,
                prior_fwl_means=fwl_m,
                prior=pr_use,
                author_lookup=author_lookup,
            )

            if feat_names is None:
                feat_names = list(row_f.keys())
                X_out = np.empty((n, len(feat_names)), dtype=np.float32)
            assert X_out is not None
            X_out[i] = [row_f[c] for c in feat_names]

    assert X_out is not None and feat_names is not None
    return X_out, feat_names
