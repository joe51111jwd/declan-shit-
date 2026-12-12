"""Fast, leak-free production NLP & semantic retrieval engine.

Combines:
1. TF-IDF word (1-2g) + char_wb (3-5g) linear heads:
   - Within-account Fixed-Effects Ridge (`fe_resid`) orthogonal to account size
   - Global anchor-residual Ridge (`resid`)
   - Flop (`y < 0.30*anchor`) & Breakout (`y > 3.0*anchor`) logistic classifiers
   - Strictly causal FWL past-centering (`score_i - causal_past_mean_u(score)` over `t_j < t_i`)
   - Strictly account-grouped inner-OOF scoring on training rows (`fit_transform_oof`) so
     downstream tree/neural models NEVER overfit to in-sample memorized TF-IDF scores!
2. Optional `minishlab/potion-base-8M` (256d, ~0.13 ms/text via `fastembed`) dense embeddings
   with graceful automatic fallback if `fastembed` or model files are unavailable:
   - Potion linear heads + compact `PCA(12)`
   - Causal `PostBased50Pct` last-15-post semantic coherence & 14d near-duplicate detection
   - Draft-to-Author-Bio semantic cosine
   - Strictly settled (`t_j <= t_i - 48h`) supervised `SAR-kNN` retrieval
"""

from __future__ import annotations

import inspect
import math
import os
import re
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, lsqr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from .features import SETTLEMENT_GAP_SECONDS, compute_causal_bounds
from .math_decoder import weighted_median_sprout
from .schemas import PredictionRequest, parse_epoch

POTION_MODEL_NAME: str = "minishlab/potion-base-8M"
DEFAULT_FASTEMBED_CACHE: str = os.environ.get("FASTEMBED_CACHE_DIR", "/tmp/fastembed_cache")

_URL_RE = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_FOURTEEN_DAYS_SEC: float = 14.0 * 86400.0
_LOGREG_HAS_ALPHA: bool = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

_POTION_SINGLETON: Any = None
_POTION_TRIED: bool = False


def clean_text_for_embed(text: Any) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return _WS_RE.sub(" ", _URL_RE.sub("", str(text))).strip()


def clean_text_for_tfidf(text: Any) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    return _WS_RE.sub(" ", _URL_RE.sub(" URLTOKEN ", str(text))).strip()


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float32)
    np.divide(x, np.where(norms > 1e-12, norms, 1.0), out=out, where=norms > 1e-12)
    return out


def get_potion_embedder(*, allow_download: bool = False) -> Any | None:
    """Lazy-load `minishlab/potion-base-8M` with graceful fallback when offline/missing."""
    global _POTION_SINGLETON, _POTION_TRIED
    if _POTION_TRIED:
        return _POTION_SINGLETON
    _POTION_TRIED = True
    try:
        from fastembed import TextEmbedding

        cache_dir = DEFAULT_FASTEMBED_CACHE
        if (
            not allow_download
            and not os.path.exists(os.path.join(cache_dir, "models--minishlab--potion-base-8M"))
            and not os.path.exists(cache_dir)
        ):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            _POTION_SINGLETON = TextEmbedding(model_name=POTION_MODEL_NAME, cache_dir=cache_dir)
        return _POTION_SINGLETON
    except Exception:
        _POTION_SINGLETON = None
        return None


def embed_texts_potion(texts: Sequence[str], *, embedder: Any | None = None, batch_size: int = 256) -> np.ndarray | None:
    """Embed texts into L2-normalized `(N, 256)` float32 vectors (empty texts -> zero vector)."""
    emb_m = embedder if embedder is not None else get_potion_embedder()
    if emb_m is None:
        return None
    n = len(texts)
    out = np.zeros((n, 256), dtype=np.float32)
    if n == 0:
        return out
    cleaned = [clean_text_for_embed(t) for t in texts]
    uniq_map: dict[str, int] = {}
    uniq: list[str] = []
    inv = np.full(n, -1, dtype=np.int32)
    for i, s in enumerate(cleaned):
        if not s:
            continue
        u = uniq_map.get(s)
        if u is None:
            u = len(uniq)
            uniq_map[s] = u
            uniq.append(s)
        inv[i] = u
    if not uniq:
        return out
    vecs = np.asarray(list(emb_m.embed(uniq, batch_size=batch_size)), dtype=np.float32)
    vecs = _l2_normalize(vecs)
    valid = inv >= 0
    out[valid] = vecs[inv[valid]]
    return out


def _fit_within_account_fe_ridge(
    X: csr_matrix | np.ndarray,
    y_log: np.ndarray,
    account_ids: np.ndarray,
    *,
    alpha: float = 30.0,
) -> np.ndarray:
    """Solve within-account Fixed-Effects Ridge `(M X)^T (M X) w + alpha w = (M X)^T (M y)`."""
    codes, _ = pd.factorize(account_ids, sort=False)
    n_acc = int(codes.max()) + 1 if len(codes) > 0 else 0
    counts = np.bincount(codes, minlength=n_acc).astype(np.float64)
    keep = counts[codes] >= 2
    if int(np.sum(keep)) < 20:
        return np.zeros(X.shape[1], dtype=np.float32)

    Xk = X[keep]
    yk = y_log[keep].astype(np.float64)
    ck = pd.factorize(codes[keep], sort=False)[0]
    n_k = int(ck.max()) + 1
    cnt_k = np.bincount(ck, minlength=n_k).astype(np.float64)
    y_means = np.bincount(ck, weights=yk, minlength=n_k) / cnt_k
    y_dm = yk - y_means[ck]
    n_rows, n_feat = Xk.shape

    def _demean(v: np.ndarray) -> np.ndarray:
        m = np.bincount(ck, weights=v, minlength=n_k) / cnt_k
        return v - m[ck]

    def _matvec(w: np.ndarray) -> np.ndarray:
        return _demean(np.asarray(Xk.dot(w), dtype=np.float64).ravel())

    def _rmatvec(u: np.ndarray) -> np.ndarray:
        return np.asarray(Xk.T.dot(_demean(np.asarray(u, dtype=np.float64).ravel())), dtype=np.float64).ravel()

    op = LinearOperator((n_rows, n_feat), matvec=_matvec, rmatvec=_rmatvec, dtype=np.float64)
    sol = lsqr(op, y_dm, damp=math.sqrt(alpha), iter_lim=35, atol=1e-4, btol=1e-4)[0]
    return np.asarray(sol, dtype=np.float32)


def _compute_single_retrieval(
    q_vec: np.ndarray,
    bio_vec: np.ndarray | None,
    draft_ts: float,
    prior_vecs: np.ndarray,
    prior_ts: np.ndarray,
    settled_vecs: np.ndarray,
    settled_views: np.ndarray,
) -> dict[str, float]:
    """Compute causal PostBased50Pct coherence, 14d near-dup, bio cosine, and settled SAR-kNN."""
    nan = float("nan")
    out: dict[str, float] = {
        "nlp_cos_bio": nan,
        "nlp_cos_last1": nan,
        "nlp_cos_last15_mean": nan,
        "nlp_cos_last15_max": nan,
        "nlp_near_dup_14d_max": nan,
        "nlp_sar_sim_top_minus_bot": nan,
        "nlp_sar_knn_wmed10": nan,
        "nlp_sar_knn_log_ratio": nan,
        "nlp_sar_knn_pred_resid": nan,
    }
    if float(np.linalg.norm(q_vec)) < 1e-6:
        return out

    if bio_vec is not None and float(np.linalg.norm(bio_vec)) > 1e-6:
        out["nlp_cos_bio"] = float(np.dot(q_vec, bio_vec))

    # Strictly prior (`t_j < t_i`, ZERO outcomes; cap to last 60 for O(1) speed)
    if len(prior_vecs) > 0:
        pv = prior_vecs[-60:]
        pt = prior_ts[-60:]
        sims_p = pv @ q_vec
        out["nlp_cos_last1"] = float(sims_p[-1])
        last15 = sims_p[-15:]
        out["nlp_cos_last15_mean"] = float(np.mean(last15))
        out["nlp_cos_last15_max"] = float(np.max(last15))
        recent14 = sims_p[pt >= draft_ts - _FOURTEEN_DAYS_SEC]
        if len(recent14) > 0:
            out["nlp_near_dup_14d_max"] = float(np.max(recent14))

    # Strictly settled (`t_j <= t_i - 48h`, last 60 settled posts)
    n_s = len(settled_views)
    if n_s >= 3 and len(settled_vecs) == n_s:
        sv = settled_vecs[-60:]
        sy = settled_views[-60:]
        sims_s = sv @ q_vec
        lv_s = np.log1p(np.maximum(sy, 0.0))
        med_s = float(np.median(lv_s))
        q25, q75 = np.quantile(lv_s, [0.25, 0.75])
        top_m = lv_s >= q75
        bot_m = lv_s <= q25
        if np.any(top_m) and np.any(bot_m):
            out["nlp_sar_sim_top_minus_bot"] = float(np.mean(sims_s[top_m]) - np.mean(sims_s[bot_m]))

        k = min(10, len(sy))
        top_idx = np.argpartition(-sims_s, k - 1)[:k]
        top_sims = sims_s[top_idx]
        w_sim = np.maximum(np.exp(6.0 * (top_sims - float(np.max(top_sims)))), 1e-4)
        knn_wm = weighted_median_sprout(sy[top_idx], time_weights=w_sim)
        out["nlp_sar_knn_wmed10"] = knn_wm
        wmed_all = weighted_median_sprout(sy[-30:])
        out["nlp_sar_knn_log_ratio"] = math.log1p(max(0.0, knn_wm)) - math.log1p(max(0.0, wmed_all))
        out["nlp_sar_knn_pred_resid"] = float(np.sum(w_sim * (lv_s[top_idx] - med_s)) / np.sum(w_sim))

    return out


class NLPEngine:
    """Self-contained production TF-IDF + Potion-8M NLP feature extractor with strict inner-OOF."""

    def __init__(self, *, use_potion: bool = True, max_features: int = 10_000, pca_dim: int = 12) -> None:
        self.use_potion = bool(use_potion)
        self.max_features = int(max_features)
        self.pca_dim = int(pca_dim)
        self.fitted: bool = False
        self.has_potion_heads: bool = False

        self.word_vec: TfidfVectorizer | None = None
        self.char_vec: TfidfVectorizer | None = None
        self.word_heads: dict[str, Any] = {}
        self.char_heads: dict[str, Any] = {}
        self.potion_heads: dict[str, Any] = {}
        self.potion_pca: PCA | None = None
        self.feature_names_: list[str] = []

    @staticmethod
    def _fit_linear_heads(
        X: Any, resid: np.ndarray, y_log: np.ndarray, y_flop: np.ndarray, y_brk: np.ndarray, account_ids: np.ndarray, alpha_r: float
    ) -> dict[str, Any]:
        ridge = Ridge(alpha=alpha_r, solver="lsqr", max_iter=150)
        ridge.fit(X, resid)
        fe_coef = _fit_within_account_fe_ridge(X, y_log, account_ids, alpha=alpha_r * 1.25)

        def _fit_clf(yb: np.ndarray) -> LogisticRegression | None:
            if len(np.unique(yb)) < 2:
                return None
            kwargs: dict[str, Any] = {"max_iter": 120, "solver": "lbfgs"}
            if _LOGREG_HAS_ALPHA:
                kwargs["alpha"] = 4.0
            else:
                kwargs["C"] = 0.25
            clf = LogisticRegression(**kwargs)
            clf.fit(X, yb)
            return clf

        return {"ridge": ridge, "fe_coef": fe_coef, "clf_flop": _fit_clf(y_flop), "clf_brk": _fit_clf(y_brk)}

    @staticmethod
    def _score_heads(heads: dict[str, Any], X: Any, prefix: str) -> dict[str, np.ndarray]:
        n = X.shape[0]
        p_flop = heads["clf_flop"].predict_proba(X)[:, 1] if heads["clf_flop"] is not None else np.full(n, 0.05)
        p_brk = heads["clf_brk"].predict_proba(X)[:, 1] if heads["clf_brk"] is not None else np.full(n, 0.15)
        return {
            f"{prefix}_resid": np.asarray(heads["ridge"].predict(X), dtype=np.float32),
            f"{prefix}_fe_resid": np.asarray(X.dot(heads["fe_coef"]), dtype=np.float32).ravel(),
            f"{prefix}_p_flop": np.asarray(p_flop, dtype=np.float32),
            f"{prefix}_p_brk": np.asarray(p_brk, dtype=np.float32),
        }

    def fit(
        self,
        texts: Sequence[str],
        y_views: np.ndarray,
        log1p_anchor: np.ndarray,
        account_ids: np.ndarray,
        *,
        embeddings: np.ndarray | None = None,
    ) -> NLPEngine:
        """Fit TF-IDF + optional Potion-8M supervised heads strictly on training rows."""
        tf_texts = [clean_text_for_tfidf(t) for t in texts]
        y_log = np.log1p(np.maximum(np.asarray(y_views, dtype=np.float64), 0.0))
        anc = np.asarray(log1p_anchor, dtype=np.float64)
        resid = np.clip(y_log - anc, -4.5, 4.5)
        anc_lin = np.maximum(np.expm1(np.clip(anc, 0.0, 18.0)), 1.0)
        y_flop = (np.asarray(y_views, dtype=np.float64) < 0.30 * anc_lin).astype(np.int32)
        y_brk = (np.asarray(y_views, dtype=np.float64) > 3.0 * anc_lin).astype(np.int32)

        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=self.max_features, min_df=3, sublinear_tf=True, dtype=np.float32
        )
        Xw = self.word_vec.fit_transform(tf_texts)
        self.word_heads = self._fit_linear_heads(Xw, resid, y_log, y_flop, y_brk, account_ids, alpha_r=30.0)

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=self.max_features, min_df=4, sublinear_tf=True, dtype=np.float32
        )
        Xc = self.char_vec.fit_transform(tf_texts)
        self.char_heads = self._fit_linear_heads(Xc, resid, y_log, y_flop, y_brk, account_ids, alpha_r=40.0)

        emb = embeddings
        if emb is None and self.use_potion:
            emb = embed_texts_potion(texts)

        if emb is not None and len(emb) == len(texts) and emb.shape[1] == 256:
            emb32 = emb.astype(np.float32, copy=False)
            self.potion_heads = self._fit_linear_heads(emb32, resid, y_log, y_flop, y_brk, account_ids, alpha_r=30.0)
            n_comp = min(self.pca_dim, max(0, emb32.shape[0] - 1), emb32.shape[1])
            if n_comp >= 2:
                self.potion_pca = PCA(n_components=n_comp, random_state=42)
                self.potion_pca.fit(emb32)
            self.has_potion_heads = True
        else:
            self.has_potion_heads = False

        self.fitted = True
        return self

    @staticmethod
    def compute_static_retrieval_batch(
        posts_df: pd.DataFrame,
        emb32: np.ndarray,
        *,
        accounts_df: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Compute parameter-free strictly causal Potion-8M coherence, bio cosine, and settled SAR-kNN."""
        n = len(posts_df)
        acct_start, settled_end, strict_prior_end = compute_causal_bounds(posts_df)
        bio_vecs: dict[str, np.ndarray] = {}
        if accounts_df is not None and "bio" in accounts_df.columns:
            a_ids = accounts_df["account_id"].astype(str).tolist()
            bios = accounts_df["bio"].fillna("").astype(str).tolist()
            b_emb = embed_texts_potion(bios)
            if b_emb is not None:
                for aid, bv in zip(a_ids, b_emb, strict=True):
                    bio_vecs[aid] = bv

        ts_arr = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
        v_arr = pd.to_numeric(posts_df["views"], errors="coerce").to_numpy(dtype=np.float64)
        acc_ids = posts_df["account_id"].astype(str).tolist()
        ret_keys = [
            "nlp_cos_bio", "nlp_cos_last1", "nlp_cos_last15_mean", "nlp_cos_last15_max",
            "nlp_near_dup_14d_max", "nlp_sar_sim_top_minus_bot", "nlp_sar_knn_wmed10",
            "nlp_sar_knn_log_ratio", "nlp_sar_knn_pred_resid",
        ]
        ret_mat = np.full((n, len(ret_keys)), np.nan, dtype=np.float32)
        for i in range(n):
            s = int(acct_start[i])
            se = int(settled_end[i])
            pe = int(strict_prior_end[i])
            r_d = _compute_single_retrieval(
                emb32[i], bio_vecs.get(acc_ids[i]), float(ts_arr[i]),
                emb32[s:pe], ts_arr[s:pe], emb32[s:se], v_arr[s:se],
            )
            ret_mat[i] = [r_d[rk] for rk in ret_keys]
        return ret_mat, ret_keys

    def _assemble_batch_features(
        self,
        posts_df: pd.DataFrame,
        raw: dict[str, np.ndarray],
        *,
        accounts_df: pd.DataFrame | None = None,
        emb32: np.ndarray | None = None,
        static_retrieval: tuple[np.ndarray, list[str]] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Apply strictly causal FWL past-centering + Potion PCA + settled SAR-kNN retrieval."""
        n = len(posts_df)
        acct_start, _, strict_prior_end = compute_causal_bounds(posts_df)
        out_cols: dict[str, np.ndarray] = {}
        bounds = np.flatnonzero(acct_start[1:] != acct_start[:-1]) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [n]))

        for k, arr in raw.items():
            out_cols[k] = arr
            fwl = np.full(n, np.nan, dtype=np.float32)
            for s, e in zip(starts, ends, strict=True):
                csum = np.concatenate(([0.0], np.cumsum(arr[s:e], dtype=np.float64)))
                p_cnt = strict_prior_end[s:e] - s
                has_p = p_cnt > 0
                if np.any(has_p):
                    fwl[s:e][has_p] = (arr[s:e][has_p] - csum[p_cnt[has_p]] / p_cnt[has_p]).astype(np.float32)
            out_cols[f"{k}_fwl"] = fwl

        if emb32 is not None:
            if self.potion_pca is not None:
                pcs = self.potion_pca.transform(emb32).astype(np.float32)
                for j in range(pcs.shape[1]):
                    out_cols[f"nlp_pot_pca_{j}"] = pcs[:, j]

            if static_retrieval is not None:
                ret_mat, ret_keys = static_retrieval
            else:
                ret_mat, ret_keys = self.compute_static_retrieval_batch(posts_df, emb32, accounts_df=accounts_df)
            for j, rk in enumerate(ret_keys):
                out_cols[rk] = ret_mat[:, j]

        names = list(out_cols.keys())
        self.feature_names_ = names
        return np.column_stack([out_cols[c] for c in names]).astype(np.float32), names

    def fit_transform_oof(
        self,
        train_posts_df: pd.DataFrame,
        y_views: np.ndarray,
        log1p_anchor: np.ndarray,
        *,
        accounts_df: pd.DataFrame | None = None,
        embeddings: np.ndarray | None = None,
        static_retrieval: tuple[np.ndarray, list[str]] | None = None,
        n_inner_folds: int = 3,
        group_folds: np.ndarray | None = None,
        seed: int = 42,
    ) -> tuple[np.ndarray, list[str]]:
        """Fit `self` on all `train_posts_df` AND return strictly account-grouped inner-OOF NLP features!"""
        texts = train_posts_df["text"].fillna("").astype(str).tolist()
        acc_ids = train_posts_df["account_id"].to_numpy()
        n = len(texts)

        emb = embeddings
        if emb is None and self.use_potion:
            emb = embed_texts_potion(texts)
        emb32 = emb.astype(np.float32, copy=False) if (emb is not None and len(emb) == n and emb.shape[1] == 256) else None

        # Fit final production model on ALL training rows (used for validation & unseen test rows!)
        self.fit(texts, y_views, log1p_anchor, acc_ids, embeddings=emb32)
        assert self.word_vec is not None and self.char_vec is not None

        # Build strictly account-disjoint inner folds for OOF scoring of training rows
        if group_folds is not None and len(group_folds) == n and len(np.unique(group_folds)) >= 2:
            uniq_f = np.unique(group_folds)
            f_map = {int(v): idx for idx, v in enumerate(uniq_f)}
            in_folds = np.array([f_map[int(v)] for v in group_folds], dtype=np.int32)
            k_folds = len(uniq_f)
        else:
            uniq_acc = np.unique(acc_ids)
            k_folds = min(n_inner_folds, len(uniq_acc))
            if k_folds < 2:
                return self.transform_batch(
                    train_posts_df, accounts_df=accounts_df, embeddings=emb32, static_retrieval=static_retrieval
                )
            rng = np.random.default_rng(seed)
            perm = rng.permutation(uniq_acc)
            acc_to_fold = {a: idx % k_folds for idx, a in enumerate(perm)}
            in_folds = np.array([acc_to_fold[a] for a in acc_ids], dtype=np.int32)

        # Reuse sparse TF-IDF matrices across inner splits (unsupervised text vocab only; labels strictly OOF!)
        tf_all = [clean_text_for_tfidf(t) for t in texts]
        Xw_all = self.word_vec.transform(tf_all)
        Xc_all = self.char_vec.transform(tf_all)

        y_log = np.log1p(np.maximum(np.asarray(y_views, dtype=np.float64), 0.0))
        anc = np.asarray(log1p_anchor, dtype=np.float64)
        resid = np.clip(y_log - anc, -4.5, 4.5)
        anc_lin = np.maximum(np.expm1(np.clip(anc, 0.0, 18.0)), 1.0)
        y_flop = (np.asarray(y_views, dtype=np.float64) < 0.30 * anc_lin).astype(np.int32)
        y_brk = (np.asarray(y_views, dtype=np.float64) > 3.0 * anc_lin).astype(np.int32)

        views_used = ["nlp_word", "nlp_char"] + (["nlp_pot"] if self.has_potion_heads else [])
        raw_oof: dict[str, np.ndarray] = {}
        for v in views_used:
            for suf in ("resid", "fe_resid", "p_flop", "p_brk"):
                raw_oof[f"{v}_{suf}"] = np.zeros(n, dtype=np.float32)

        for f_id in range(k_folds):
            tr_idx = np.flatnonzero(in_folds != f_id)
            va_idx = np.flatnonzero(in_folds == f_id)
            w_h = self._fit_linear_heads(Xw_all[tr_idx], resid[tr_idx], y_log[tr_idx], y_flop[tr_idx], y_brk[tr_idx], acc_ids[tr_idx], alpha_r=30.0)
            c_h = self._fit_linear_heads(Xc_all[tr_idx], resid[tr_idx], y_log[tr_idx], y_flop[tr_idx], y_brk[tr_idx], acc_ids[tr_idx], alpha_r=40.0)
            for k, arr in {
                **self._score_heads(w_h, Xw_all[va_idx], "nlp_word"),
                **self._score_heads(c_h, Xc_all[va_idx], "nlp_char"),
            }.items():
                raw_oof[k][va_idx] = arr
            if self.has_potion_heads and emb32 is not None:
                p_h = self._fit_linear_heads(emb32[tr_idx], resid[tr_idx], y_log[tr_idx], y_flop[tr_idx], y_brk[tr_idx], acc_ids[tr_idx], alpha_r=30.0)
                for k, arr in self._score_heads(p_h, emb32[va_idx], "nlp_pot").items():
                    raw_oof[k][va_idx] = arr

        for suf in ("resid", "fe_resid", "p_flop", "p_brk"):
            raw_oof[f"nlp_mv_{suf}"] = np.mean([raw_oof[f"{v}_{suf}"] for v in views_used], axis=0).astype(np.float32)

        return self._assemble_batch_features(
            train_posts_df, raw_oof, accounts_df=accounts_df, emb32=emb32, static_retrieval=static_retrieval
        )

    def transform_batch(
        self,
        posts_df: pd.DataFrame,
        *,
        accounts_df: pd.DataFrame | None = None,
        embeddings: np.ndarray | None = None,
        static_retrieval: tuple[np.ndarray, list[str]] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Transform unseen validation/test `posts_df` using the fitted production NLP heads."""
        if not self.fitted or self.word_vec is None or self.char_vec is None:
            return np.empty((len(posts_df), 0), dtype=np.float32), []

        texts = posts_df["text"].fillna("").astype(str).tolist()
        tf_texts = [clean_text_for_tfidf(t) for t in texts]
        n = len(texts)

        raw: dict[str, np.ndarray] = {}
        raw.update(self._score_heads(self.word_heads, self.word_vec.transform(tf_texts), "nlp_word"))
        raw.update(self._score_heads(self.char_heads, self.char_vec.transform(tf_texts), "nlp_char"))

        emb = embeddings
        if emb is None and self.has_potion_heads:
            emb = embed_texts_potion(texts)
        emb32 = emb.astype(np.float32, copy=False) if (self.has_potion_heads and emb is not None and len(emb) == n) else None

        views_used = ["nlp_word", "nlp_char"]
        if emb32 is not None:
            raw.update(self._score_heads(self.potion_heads, emb32, "nlp_pot"))
            views_used.append("nlp_pot")

        for suffix in ("resid", "fe_resid", "p_flop", "p_brk"):
            raw[f"nlp_mv_{suffix}"] = np.mean([raw[f"{v}_{suffix}"] for v in views_used], axis=0).astype(np.float32)

        return self._assemble_batch_features(
            posts_df, raw, accounts_df=accounts_df, emb32=emb32, static_retrieval=static_retrieval
        )

    def transform_single(self, req: PredictionRequest) -> tuple[dict[str, float], np.ndarray | None]:
        """Single-post strictly causal NLP extraction (`< 5 ms` with Potion-8M)."""
        if not self.fitted or self.word_vec is None or self.char_vec is None:
            return {}, None

        draft_ts = parse_epoch(req.draft.created_at_epoch, req.draft.scheduled_at_utc)
        prior_hist = [
            (parse_epoch(h.created_at_epoch, h.created_at_utc, default=draft_ts - 3.0 * 86400.0), h)
            for h in req.history
            if not h.is_repost_of_other
        ]
        prior_hist = [(t, h) for t, h in prior_hist if t < draft_ts]
        prior_hist.sort(key=lambda x: x[0])

        all_texts = [h.text for _, h in prior_hist] + [req.draft.text]
        tf_texts = [clean_text_for_tfidf(t) for t in all_texts]
        raw: dict[str, np.ndarray] = {}
        raw.update(self._score_heads(self.word_heads, self.word_vec.transform(tf_texts), "nlp_word"))
        raw.update(self._score_heads(self.char_heads, self.char_vec.transform(tf_texts), "nlp_char"))

        emb_all = embed_texts_potion(all_texts) if self.has_potion_heads else None
        views_used = ["nlp_word", "nlp_char"]
        draft_emb: np.ndarray | None = None
        if emb_all is not None:
            raw.update(self._score_heads(self.potion_heads, emb_all, "nlp_pot"))
            views_used.append("nlp_pot")
            draft_emb = emb_all[-1]

        for suffix in ("resid", "fe_resid", "p_flop", "p_brk"):
            raw[f"nlp_mv_{suffix}"] = np.mean([raw[f"{v}_{suffix}"] for v in views_used], axis=0).astype(np.float32)

        feats: dict[str, float] = {}
        n_prior = len(prior_hist)
        for k, arr in raw.items():
            val = float(arr[-1])
            feats[k] = val
            feats[f"{k}_fwl"] = float(val - float(np.mean(arr[:-1]))) if n_prior > 0 else float("nan")

        if emb_all is not None and draft_emb is not None:
            if self.potion_pca is not None:
                pc = self.potion_pca.transform(draft_emb[None, :])[0]
                for j, v in enumerate(pc):
                    feats[f"nlp_pot_pca_{j}"] = float(v)

            bio_vec = None
            if req.account.bio:
                b_arr = embed_texts_potion([req.account.bio])
                if b_arr is not None:
                    bio_vec = b_arr[0]

            prior_vecs = emb_all[:-1]
            prior_ts = np.array([t for t, _ in prior_hist], dtype=np.float64)
            s_idx: list[int] = []
            s_views: list[float] = []
            for idx_p, (t_j, h) in enumerate(prior_hist):
                is_s = (t_j <= draft_ts - SETTLEMENT_GAP_SECONDS + 1e-6) and (h.is_settled_48h is not False)
                if is_s and h.views is not None and math.isfinite(float(h.views)) and float(h.views) >= 0.0:
                    s_idx.append(idx_p)
                    s_views.append(float(h.views))

            s_vecs = prior_vecs[s_idx] if s_idx else np.empty((0, 256), dtype=np.float32)
            s_v_arr = np.asarray(s_views, dtype=np.float64)
            feats.update(_compute_single_retrieval(draft_emb, bio_vec, draft_ts, prior_vecs, prior_ts, s_vecs, s_v_arr))

        return {k: float(np.float32(v)) for k, v in feats.items()}, draft_emb

    @property
    def backend_name(self) -> str:
        if not self.fitted:
            return "none"
        return "tfidf+potion-8M" if self.has_potion_heads else "tfidf-only"
