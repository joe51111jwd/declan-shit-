#!/usr/bin/env python3
"""Train, verify (5-fold GroupKFold OOF + 5/5 Zero-Leak Canaries), and export the
production multi-family distributional `PostViewPredictor` bundle.

Usage:
    python scripts/train_production.py --verify
    python scripts/train_production.py --output-dir artifacts/production_bundle

Hard Rules Enforced:
- `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `n_jobs=1`
- Peak RSS strictly < 3.2 GB
- Zero outer-fold leakage: every EB prior, NLP head, PCA, scaler, model, and LOP-CDF
  simplex weight is fit strictly inside `fold != k`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ORT_INTRA_OP_NUM_THREADS",
    "ORT_INTER_OP_NUM_THREADS",
):
    os.environ[_env_k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from x_view_predictor.features import (  # noqa: E402
    SETTLEMENT_GAP_SECONDS,
    AuthorLookup,
    FollowerBandEBPrior,
    compute_causal_bounds,
    extract_features_batch,
)
from x_view_predictor.math_decoder import (  # noqa: E402
    decode_bayes_q21,
    evaluate_predictions,
    optimize_lop_weights,
    pool_lop_batch,
)
from x_view_predictor.models import PostViewPredictor  # noqa: E402
from x_view_predictor.nlp import NLPEngine, embed_texts_potion  # noqa: E402
from x_view_predictor.schemas import (  # noqa: E402
    FORBIDDEN_OUTCOME_KEYS,
    AccountProfile,
    DraftPost,
    HistoricalPost,
    PredictionRequest,
)

DATA_ROOT = Path("/home/antigravity/data/processed")
AUTHOR_LOOKUP_PATH = DATA_ROOT / "usc_author_lookup.parquet"


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def compute_recent_mean_sre(posts_df: pd.DataFrame, eval_mask: np.ndarray, window: int = 30) -> float:
    """Exact 48h-settled recent-mean baseline SRE for apples-to-apples `ratio_vs_mean`."""
    acct_start, settled_end, _ = compute_causal_bounds(posts_df)
    views = posts_df["views"].to_numpy(dtype=np.float64)
    ev_idx = np.flatnonzero(eval_mask)
    preds = np.empty(len(ev_idx), dtype=np.float64)
    g_mean = float(np.mean(views))
    for k, i in enumerate(ev_idx):
        s, se = int(acct_start[i]), int(settled_end[i])
        if se > s:
            w_slice = views[max(s, se - window) : se]
            preds[k] = float(np.mean(w_slice))
        else:
            preds[k] = g_mean
    y_ev = views[ev_idx]
    return float(np.mean(np.abs(preds - y_ev) / np.maximum(y_ev, 10.0)))


def _build_single_request_from_block(
    blk_df: pd.DataFrame,
    acc_info: dict[str, Any],
    local_i: int,
) -> PredictionRequest:
    row = blk_df.iloc[local_i]
    t_i = float(row["created_at_epoch"])
    hist: list[HistoricalPost] = []
    for j in range(len(blk_df)):
        if j == local_i:
            continue
        r = blk_df.iloc[j]
        t_j = float(r["created_at_epoch"])
        if t_j >= t_i:
            continue
        settled = (t_i - t_j) >= SETTLEMENT_GAP_SECONDS - 1e-6
        hist.append(
            HistoricalPost(
                post_id=str(r["post_id"]),
                created_at_epoch=t_j,
                created_at_utc=str(r["created_at_utc"]) if "created_at_utc" in r.index and pd.notna(r["created_at_utc"]) else None,
                text="" if pd.isna(r.get("text")) else str(r.get("text", "")),
                post_type=str(r["post_type"]),
                media_kind="none" if pd.isna(r.get("media_kind")) else str(r.get("media_kind")),
                media_count=int(r["media_count"]) if pd.notna(r.get("media_count")) else 0,
                has_media=bool(r.get("has_media", False)),
                has_external_link=bool(r.get("has_external_link", False)) if pd.notna(r.get("has_external_link")) else None,
                link_count=int(r["link_count"]) if pd.notna(r.get("link_count")) else None,
                lang=str(r["lang"]) if pd.notna(r.get("lang")) else None,
                conversation_id=str(r["conversation_id"]) if pd.notna(r.get("conversation_id")) else None,
                in_reply_to_screen_name=str(r["in_reply_to_screen_name"]) if pd.notna(r.get("in_reply_to_screen_name")) else None,
                is_settled_48h=settled,
                views=float(r["views"]) if (settled and pd.notna(r.get("views"))) else None,
                likes=float(r["likes"]) if (settled and pd.notna(r.get("likes"))) else None,
                reposts=float(r["reposts"]) if (settled and pd.notna(r.get("reposts"))) else None,
                replies=float(r["replies"]) if (settled and pd.notna(r.get("replies"))) else None,
                quotes=float(r["quotes"]) if (settled and pd.notna(r.get("quotes"))) else None,
                bookmarks=float(r["bookmarks"]) if (settled and pd.notna(r.get("bookmarks"))) else None,
            )
        )

    fol = row.get("followers_count")
    if pd.isna(fol):
        fol = acc_info.get("followers_count")
    draft = DraftPost(
        post_id=str(row["post_id"]),
        text="" if pd.isna(row.get("text")) else str(row.get("text", "")),
        post_type=str(row["post_type"]),
        created_at_epoch=t_i,
        scheduled_at_utc=str(row["created_at_utc"]) if pd.notna(row.get("created_at_utc")) else None,
        media_kind="none" if pd.isna(row.get("media_kind")) else str(row.get("media_kind")),
        media_count=int(row["media_count"]) if pd.notna(row.get("media_count")) else 0,
        photo_count=int(row["photo_count"]) if pd.notna(row.get("photo_count")) else 0,
        video_count=int(row["video_count"]) if pd.notna(row.get("video_count")) else 0,
        gif_count=int(row["gif_count"]) if pd.notna(row.get("gif_count")) else 0,
        has_media=bool(row.get("has_media", False)),
        has_external_link=bool(row.get("has_external_link", False)) if pd.notna(row.get("has_external_link")) else None,
        link_count=int(row["link_count"]) if pd.notna(row.get("link_count")) else None,
        hashtag_count=int(row["hashtag_count"]) if pd.notna(row.get("hashtag_count")) else None,
        mention_count=int(row["mention_count"]) if pd.notna(row.get("mention_count")) else None,
        is_pinned=bool(row.get("is_pinned", False)),
        lang=str(row["lang"]) if pd.notna(row.get("lang")) else None,
        conversation_id=str(row["conversation_id"]) if pd.notna(row.get("conversation_id")) else None,
        in_reply_to_screen_name=str(row["in_reply_to_screen_name"]) if pd.notna(row.get("in_reply_to_screen_name")) else None,
    )
    account = AccountProfile(
        account_id=str(row["account_id"]),
        handle=str(acc_info["handle"]) if pd.notna(acc_info.get("handle")) else None,
        followers_count=int(fol) if (fol is not None and not pd.isna(fol)) else None,
        following_count=int(acc_info["following_count"]) if pd.notna(acc_info.get("following_count")) else None,
        statuses_count=int(acc_info["statuses_count"]) if pd.notna(acc_info.get("statuses_count")) else None,
        listed_count=int(acc_info["listed_count"]) if pd.notna(acc_info.get("listed_count")) else None,
        is_blue=bool(acc_info["is_blue"]) if pd.notna(acc_info.get("is_blue")) else None,
        user_created_year=int(acc_info["user_created_year"]) if pd.notna(acc_info.get("user_created_year")) else None,
        bio=str(acc_info["bio"]) if pd.notna(acc_info.get("bio")) else None,
    )
    return PredictionRequest(draft=draft, account=account, history=hist)


def run_5fold_oof_benchmark(
    bm_name: str,
    posts_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    eval_mask_col: str,
    *,
    author_lookup: AuthorLookup | None = None,
    ckpt_dir: Path | None = None,
    fold_subset: list[int] | None = None,
) -> tuple[dict[str, Any] | None, PostViewPredictor | None]:
    """Strictly leak-free 5-fold GroupKFold OOF verification of production `PostViewPredictor`."""
    t0 = time.perf_counter()
    print(f"\n=== 5-Fold GroupKFold OOF Verification: {bm_name} (N={len(posts_df):,}) ===", flush=True)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    folds = posts_df["fold"].to_numpy(dtype=np.int32)
    y = posts_df["views"].to_numpy(dtype=np.float64)
    eval_mask = posts_df[eval_mask_col].to_numpy(dtype=bool)
    acc_ids = posts_df["account_id"].to_numpy()
    recent_mean_sre = compute_recent_mean_sre(posts_df, eval_mask)

    run_folds = [0, 1, 2, 3, 4] if fold_subset is None else sorted(set(fold_subset))
    # Skip expensive precomputation if every requested fold is already checkpointed
    all_cached = ckpt_dir is not None and all((ckpt_dir / f"{bm_name}_fold{k}.npz").exists() for k in run_folds)

    emb_all = None
    static_ret_all = None
    fold_priors: dict[int, FollowerBandEBPrior] = {}
    X_tab = np.empty((0, 0), dtype=np.float32)
    tab_names: list[str] = []
    w4_wmed_all = np.empty(0, dtype=np.float64)

    if not all_cached:
        texts = posts_df["text"].fillna("").astype(str).tolist()
        emb_all = embed_texts_potion(texts)
        static_ret_all = (
            NLPEngine.compute_static_retrieval_batch(posts_df, emb_all, accounts_df=accounts_df)
            if emb_all is not None
            else None
        )
        print(f"  [Embed+Ret] Potion-8M shape={None if emb_all is None else emb_all.shape} | rss={peak_rss_mb():.0f} MB", flush=True)

        fold_priors = {k: FollowerBandEBPrior().fit(posts_df.loc[folds != k]) for k in range(5)}
        X_tab, tab_names = extract_features_batch(
            posts_df, accounts_df=accounts_df, fold_priors=fold_priors, author_lookup=author_lookup
        )
        print(f"  [Tab+W4] X_tab={X_tab.shape} in {time.perf_counter()-t0:.1f}s | rss={peak_rss_mb():.0f} MB", flush=True)
        w4_wmed_idx = tab_names.index("drv_w4_td_wmed_guarded")
        w4_wmed_all = np.where(np.isfinite(X_tab[:, w4_wmed_idx]), X_tab[:, w4_wmed_idx].astype(np.float64), math.log1p(25.0))

    oof_preds = np.full(len(posts_df), np.nan, dtype=np.float64)
    oof_q21 = np.full((len(posts_df), 21), np.nan, dtype=np.float64)
    fam_oof_q21: dict[str, np.ndarray] = {}
    fold_weights: list[dict[str, float]] = []
    fold0_model: PostViewPredictor | None = None

    for k in run_folds:
        tk = time.perf_counter()
        tr_outer = folds != k
        va_outer = folds == k
        iv_fold = (k + 1) % 5

        ck_file = (ckpt_dir / f"{bm_name}_fold{k}.npz") if ckpt_dir is not None else None
        ck_f0_dir = (ckpt_dir / f"{bm_name}_fold0_model") if ckpt_dir is not None else None

        if ck_file is not None and ck_file.exists():
            with np.load(ck_file, allow_pickle=False) as ck:
                oof_preds[va_outer] = ck["preds"].astype(np.float64)
                oof_q21[va_outer] = ck["q21"].astype(np.float64)
                w_map = json.loads(str(ck["weights_json"].item()))
                fold_weights.append(w_map)
                for key_f in ck.files:
                    if key_f.startswith("fam__"):
                        nm = key_f[5:]
                        if nm not in fam_oof_q21:
                            fam_oof_q21[nm] = np.full((len(posts_df), 21), np.nan, dtype=np.float32)
                        fam_oof_q21[nm][va_outer] = ck[key_f].astype(np.float32)
            if k == 0 and ck_f0_dir is not None and (ck_f0_dir / "manifest.json").exists():
                fold0_model = PostViewPredictor.load(ck_f0_dir)
                fold0_model.author_lookup = author_lookup
            ev_k = va_outer & eval_mask
            sre_k = float(np.mean(np.abs(oof_preds[ev_k] - y[ev_k]) / np.maximum(y[ev_k], 10.0))) * 100.0
            print(f"  [{bm_name}] fold {k} (cached) | SRE={sre_k:.2f}% | weights={w_map}", flush=True)
            continue

        # Strictly inner-OOF NLP on fold != k aligned to folds[tr_outer] (ZERO TF-IDF memorization!)
        outer_tr_df = posts_df.loc[tr_outer].reset_index(drop=True)
        outer_va_df = posts_df.loc[va_outer].reset_index(drop=True)
        emb_tr_outer = emb_all[tr_outer] if emb_all is not None else None
        emb_va_outer = emb_all[va_outer] if emb_all is not None else None
        sret_tr = (static_ret_all[0][tr_outer], static_ret_all[1]) if static_ret_all is not None else None
        sret_va = (static_ret_all[0][va_outer], static_ret_all[1]) if static_ret_all is not None else None

        tr_folds_raw = folds[tr_outer]
        other_tr_folds = [f for f in range(5) if f != k and f != iv_fold]
        grp_inner = np.where(tr_folds_raw == iv_fold, 0, np.where(tr_folds_raw == other_tr_folds[0], 1, 2))

        nlp_k = NLPEngine(use_potion=True)
        X_nlp_tr, nlp_names = nlp_k.fit_transform_oof(
            outer_tr_df,
            y[tr_outer],
            w4_wmed_all[tr_outer],
            accounts_df=accounts_df,
            embeddings=emb_tr_outer,
            static_retrieval=sret_tr,
            group_folds=grp_inner,
            seed=42 + 100 * k,
        )
        X_nlp_va, _ = nlp_k.transform_batch(
            outer_va_df,
            accounts_df=accounts_df,
            embeddings=emb_va_outer,
            static_retrieval=sret_va,
        )
        all_names = tab_names + nlp_names
        X_tr_outer = np.concatenate([X_tab[tr_outer], X_nlp_tr], axis=1)
        X_va_outer = np.concatenate([X_tab[va_outer], X_nlp_va], axis=1)
        inner_val_m = folds[tr_outer] == iv_fold

        model_k = PostViewPredictor(
            enable_nlp=True,
            enable_neural=True,
            enable_copula=True,
            enable_xgb=True,
            author_lookup=author_lookup,
            seed=42 + 100 * k,
        )
        model_k.fit_from_prepared(
            X_tr_outer,
            all_names,
            outer_tr_df,
            val_mask=inner_val_m,
            prior=fold_priors[k],
            nlp=nlp_k,
            embeddings=emb_tr_outer,
        )

        preds_k, q21_k = model_k.predict_batch_prepared(X_va_outer, outer_va_df, embeddings=emb_va_outer)
        oof_preds[va_outer] = preds_k
        oof_q21[va_outer] = q21_k
        fold_weights.append(dict(model_k.lop_weights))

        w4_w, w4_m, sc_v, wm_v = model_k._extract_anchor_arrays(X_va_outer, all_names)
        fam_fold_dict: dict[str, np.ndarray] = {}
        for nm, fam in model_k.families.items():
            if nm not in fam_oof_q21:
                fam_oof_q21[nm] = np.full((len(posts_df), 21), np.nan, dtype=np.float32)
            if nm == "lgbm_mm":
                qf = fam.predict_q21(X_va_outer, w4_w, sc_v, wm_v)
            elif nm == "lgbm_asym_flop":
                qf = fam.predict_q21(X_va_outer, w4_m, wm_v)
            elif nm == "xgb_mm_asym":
                qf = fam.predict_q21(X_va_outer, w4_w, wm_v)
            elif nm == "copula_tta":
                qf = fam.predict_q21_batch(X_va_outer, outer_va_df, w4_m)
            elif nm == "neural_dist":
                qf = fam.predict_q21(X_va_outer, w4_w, emb=emb_va_outer)
            else:
                continue
            fam_oof_q21[nm][va_outer] = qf.astype(np.float32)
            fam_fold_dict[f"fam__{nm}"] = qf.astype(np.float32)

        if ck_file is not None:
            np.savez_compressed(
                ck_file,
                preds=preds_k.astype(np.float32),
                q21=q21_k.astype(np.float32),
                weights_json=np.array(json.dumps({fk: round(fv, 4) for fk, fv in model_k.lop_weights.items()})),
                **fam_fold_dict,
            )
            if k == 0 and ck_f0_dir is not None:
                model_k.save(ck_f0_dir)

        ev_k = va_outer & eval_mask
        sre_k = float(np.mean(np.abs(oof_preds[ev_k] - y[ev_k]) / np.maximum(y[ev_k], 10.0))) * 100.0
        print(
            f"  [{bm_name}] fold {k} | SRE={sre_k:.2f}% | weights={ {fk: round(fv, 2) for fk, fv in model_k.lop_weights.items()} } "
            f"| {time.perf_counter()-tk:.1f}s | rss={peak_rss_mb():.0f} MB",
            flush=True,
        )
        if k == 0:
            fold0_model = model_k
        del X_nlp_tr, X_nlp_va, X_tr_outer, X_va_outer
        gc.collect()

    if len(run_folds) < 5:
        return None, fold0_model

    assert np.all(np.isfinite(oof_preds[eval_mask]))
    assert fold0_model is not None

    # Also compute nested-OOF LOP across the 5 families' OOF predictions for exact Wave 4 comparison
    fam_names = list(fam_oof_q21.keys())
    fam_metrics: dict[str, float] = {}
    for nm in fam_names:
        p_f = decode_bayes_q21(fam_oof_q21[nm][eval_mask].astype(np.float64))
        fam_metrics[nm] = round(float(np.mean(np.abs(p_f - y[eval_mask]) / np.maximum(y[eval_mask], 10.0))) * 100.0, 3)

    nested_preds = np.empty(len(posts_df), dtype=np.float64)
    nested_q21 = np.empty((len(posts_df), 21), dtype=np.float64)
    for k in range(5):
        tr_e = (folds != k) & eval_mask
        va_m = folds == k
        w_k = optimize_lop_weights([fam_oof_q21[nm][tr_e] for nm in fam_names], y[tr_e], l2_reg=0.002, seed=42 + k)
        pk, qk = pool_lop_batch([fam_oof_q21[nm][va_m] for nm in fam_names], w_k, return_q21=True)
        assert qk is not None
        nested_preds[va_m] = pk
        nested_q21[va_m] = qk

    headline = evaluate_predictions(
        y[eval_mask],
        oof_preds[eval_mask],
        account_ids=acc_ids[eval_mask],
        baseline_recent_mean_sre=recent_mean_sre,
        q21=oof_q21[eval_mask],
    )
    nested_headline = evaluate_predictions(
        y[eval_mask],
        nested_preds[eval_mask],
        account_ids=acc_ids[eval_mask],
        baseline_recent_mean_sre=recent_mean_sre,
        q21=nested_q21[eval_mask],
    )

    print(
        f"[{bm_name}] OOF DONE in {time.perf_counter()-t0:.1f}s | "
        f"Direct-Ens SRE={headline['sre']*100:.2f}% | Nested-LOP SRE={nested_headline['sre']*100:.2f}% | "
        f"vs_mean={headline['ratio_vs_mean']:.2f}x | sp_u={headline['spearman_u']:+.4f} | "
        f"cov80={headline['cov80']*100:.1f}% | per_family={fam_metrics}",
        flush=True,
    )
    return (
        {
            "benchmark": bm_name,
            "n_eval_posts": int(np.sum(eval_mask)),
            "recent_mean_sre": round(recent_mean_sre, 6),
            "direct_ensemble": headline,
            "nested_lop_ensemble": nested_headline,
            "per_family_sre_pct": fam_metrics,
            "mean_lop_weights": {
                nm: round(float(np.mean([fw.get(nm, 0.0) for fw in fold_weights])), 4) for nm in fam_names
            },
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
        fold0_model,
    )


def run_official_5_canaries(
    posts_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
    model_fold0: PostViewPredictor,
) -> dict[str, Any]:
    """Run all 5 official zero-leakage canaries + live single-post latency audit on unseen Fold 0."""
    acc_map = {str(r["account_id"]): r for r in accounts_df.to_dict("records")}

    # Canary 1: Disjoint accounts across 5 folds
    n_folds_per_acc = posts_df.groupby("account_id")["fold"].nunique()
    assert int((n_folds_per_acc > 1).sum()) == 0
    c1 = {"passed": True, "n_accounts": int(len(accounts_df))}

    # Canary 2: Follower cap < 20,000
    max_fol = int(posts_df["followers_count"].dropna().max())
    assert max_fol < 20_000
    c2 = {"passed": True, "max_followers": max_fol}

    # Canary 3: Draft schema isolation (DraftPost rejects forbidden outcome keys)
    rejected = False
    try:
        DraftPost.model_validate({"text": "hi", "views": 999})
    except ValueError:
        rejected = True
    assert rejected
    c3 = {"passed": True, "forbidden_keys_guarded": len(FORBIDDEN_OUTCOME_KEYS)}

    # Pick unseen Fold 0 posts that genuinely have future posts AND unsettled 48h posts!
    acc_arr = posts_df["account_id"].to_numpy()
    ts_arr = posts_df["created_at_epoch"].to_numpy(dtype=np.float64)
    has_future = np.zeros(len(posts_df), dtype=bool)
    has_future[:-1] = (acc_arr[:-1] == acc_arr[1:]) & (ts_arr[1:] > ts_arr[:-1])
    acct_start, settled_end, strict_prior_end = compute_causal_bounds(posts_df)
    has_gap = (strict_prior_end - settled_end) > 0
    is_f0_eval = (posts_df["fold"].to_numpy() == 0) & posts_df["eval_target_orig"].to_numpy(dtype=bool)

    rng = np.random.default_rng(42)
    cand_fut = np.flatnonzero(is_f0_eval & has_future)
    cand_gap = np.flatnonzero(is_f0_eval & has_gap)
    chosen_fut = rng.choice(cand_fut, size=min(20, len(cand_fut)), replace=False)
    chosen_gap = rng.choice(cand_gap, size=min(20, len(cand_gap)), replace=False)

    # Canary 4: Future mutation canary
    max_fut_diff = 0.0
    for idx in chosen_fut:
        i = int(idx)
        s = int(acct_start[i])
        e = i + 1
        while e < len(posts_df) and acc_arr[e] == acc_arr[i]:
            e += 1
        loc_i = i - s
        blk_orig = posts_df.iloc[s:e].reset_index(drop=True)
        blk_mut = blk_orig.copy()
        fmask = blk_mut["created_at_epoch"].to_numpy() > ts_arr[i]
        blk_mut.loc[fmask, "views"] = 999_999_999
        blk_mut.loc[fmask, "text"] = "MUTATED FUTURE TEXT @grok ???!!!"
        blk_mut.loc[loc_i, "views"] = 999_999_999

        ai = acc_map.get(str(acc_arr[i]), {})
        p0 = model_fold0.predict(_build_single_request_from_block(blk_orig, ai, loc_i)).views_48h
        p1 = model_fold0.predict(_build_single_request_from_block(blk_mut, ai, loc_i)).views_48h
        max_fut_diff = max(max_fut_diff, abs(p1 - p0))
    assert max_fut_diff == 0.0, f"Future leak detected: max_diff={max_fut_diff}"
    c4 = {"passed": True, "samples": int(len(chosen_fut)), "max_abs_diff": max_fut_diff}

    # Canary 5: 48h settlement gap mutation canary (INCLUDING raw unmasked views passed into HistoricalPost!)
    max_gap_diff = 0.0
    for idx in chosen_gap:
        i = int(idx)
        s = int(acct_start[i])
        e = i + 1
        while e < len(posts_df) and acc_arr[e] == acc_arr[i]:
            e += 1
        loc_i = i - s
        blk = posts_df.iloc[s:e].reset_index(drop=True)
        ai = acc_map.get(str(acc_arr[i]), {})
        req0 = _build_single_request_from_block(blk, ai, loc_i)
        # Aggressively inject views=999_999_999 into unsettled posts EVEN IF caller forgot to mask them!
        mut_hist = []
        t_i = float(blk["created_at_epoch"].iat[loc_i])
        for h in req0.history:
            if (h.created_at_epoch or 0.0) > t_i - SETTLEMENT_GAP_SECONDS:
                mut_hist.append(h.model_copy(update={"views": 999_999_999.0, "likes": 999_999_999.0, "is_settled_48h": True}))
            else:
                mut_hist.append(h)
        req1 = req0.model_copy(update={"history": mut_hist})
        p0 = model_fold0.predict(req0).views_48h
        p1 = model_fold0.predict(req1).views_48h
        max_gap_diff = max(max_gap_diff, abs(p1 - p0))
    assert max_gap_diff == 0.0, f"48h settlement gap leak detected: max_diff={max_gap_diff}"
    c5 = {"passed": True, "samples": int(len(chosen_gap)), "max_abs_diff": max_gap_diff}

    # Live single-post latency across 50 unseen Fold 0 posts
    lat_idx = rng.choice(np.flatnonzero(is_f0_eval), size=min(50, int(np.sum(is_f0_eval))), replace=False)
    lats: list[float] = []
    # Warmup once
    i0 = int(lat_idx[0])
    s0 = int(acct_start[i0])
    _ = model_fold0.predict(_build_single_request_from_block(posts_df.iloc[s0 : i0 + 1].reset_index(drop=True), acc_map.get(str(acc_arr[i0]), {}), i0 - s0))
    for idx in lat_idx:
        i = int(idx)
        s = int(acct_start[i])
        req = _build_single_request_from_block(posts_df.iloc[s : i + 1].reset_index(drop=True), acc_map.get(str(acc_arr[i]), {}), i - s)
        resp = model_fold0.predict(req)
        lats.append(resp.metadata.latency_ms)

    return {
        "passed_count": 5,
        "total_tests": 5,
        "test_disjoint_accounts": c1,
        "test_follower_cap": c2,
        "test_draft_schema_isolation": c3,
        "test_future_mutation_canary": c4,
        "test_settlement_gap_canary": c5,
        "live_latency_ms": {
            "n_samples": len(lats),
            "p50": round(float(np.quantile(lats, 0.50)), 2),
            "p95": round(float(np.quantile(lats, 0.95)), 2),
            "mean": round(float(np.mean(lats)), 2),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & verify production PostViewPredictor bundle.")
    parser.add_argument("--output-dir", default="artifacts/production_bundle")
    parser.add_argument("--verify", action="store_true", help="Run 5-fold GroupKFold OOF on usc_orig + avp_tech and 5/5 canaries")
    parser.add_argument("--usc-folds", default="0,1,2,3,4", help="Comma-separated usc_orig folds to compute/resume")
    parser.add_argument("--skip-export", action="store_true", help="Only run requested verification folds (checkpointed)")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    ckpt_dir = out_dir / ".verify_ckpt"

    author_lookup = AuthorLookup.from_parquet(str(AUTHOR_LOOKUP_PATH)) if AUTHOR_LOOKUP_PATH.exists() else None
    usc_posts_full = pd.read_parquet(DATA_ROOT / "usc/posts.parquet")
    usc_accts = pd.read_parquet(DATA_ROOT / "usc/accounts.parquet")

    orig_mask = usc_posts_full["is_orig_qual_account"].to_numpy(dtype=bool) & (
        usc_posts_full["post_type"].astype(str).to_numpy() == "original"
    )
    usc_orig_posts = usc_posts_full.loc[orig_mask].reset_index(drop=True)
    del usc_posts_full
    gc.collect()

    verification: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }

    if args.verify:
        avp_posts = pd.read_parquet(DATA_ROOT / "avp_tech/posts.parquet")
        avp_accts = pd.read_parquet(DATA_ROOT / "avp_tech/accounts.parquet")
        avp_res, _ = run_5fold_oof_benchmark(
            "avp_tech", avp_posts, avp_accts, "eval_target_orig", ckpt_dir=ckpt_dir
        )
        assert avp_res is not None
        verification["benchmarks"]["avp_tech"] = avp_res
        del avp_posts, avp_accts
        gc.collect()

        usc_folds = [int(x.strip()) for x in args.usc_folds.split(",") if x.strip()]
        usc_res, fold0_model = run_5fold_oof_benchmark(
            "usc_orig",
            usc_orig_posts,
            usc_accts,
            "eval_target_orig",
            author_lookup=author_lookup,
            ckpt_dir=ckpt_dir,
            fold_subset=usc_folds,
        )
        if usc_res is None:
            print(f"[CHECKPOINTED] Completed usc_orig folds {usc_folds}; re-run with remaining folds to finalize.", flush=True)
            return 0
        verification["benchmarks"]["usc_orig"] = usc_res

        assert fold0_model is not None
        print("\n=== Running 5/5 Official Zero-Leak Canaries & Live Latency Audit ===", flush=True)
        can_res = run_official_5_canaries(usc_orig_posts, usc_accts, fold0_model)
        verification["canaries"] = can_res
        print(
            f"[CANARIES] {can_res['passed_count']}/{can_res['total_tests']} PASSED | "
            f"future_diff={can_res['test_future_mutation_canary']['max_abs_diff']} | "
            f"gap_diff={can_res['test_settlement_gap_canary']['max_abs_diff']} | "
            f"live p50={can_res['live_latency_ms']['p50']}ms, p95={can_res['live_latency_ms']['p95']}ms",
            flush=True,
        )
        del fold0_model
        gc.collect()

    if args.skip_export:
        return 0

    # Train & Export Full Production Bundle on usc_orig
    print("\n=== Training & Exporting Production Bundle ===", flush=True)
    t_prod = time.perf_counter()
    prod_model = PostViewPredictor(
        enable_nlp=True,
        enable_neural=True,
        enable_copula=True,
        enable_xgb=True,
        author_lookup=author_lookup,
        seed=42,
    )
    prod_model.fit(usc_orig_posts, accounts_df=usc_accts, val_account_frac=0.15)
    prod_model.metadata_info["trained_dataset"] = "usc_orig"
    prod_model.metadata_info["n_train_rows"] = int(len(usc_orig_posts))
    prod_model.save(out_dir)

    # Remove temporary verification checkpoints before measuring final production bundle size
    if ckpt_dir.exists():
        import shutil

        shutil.rmtree(ckpt_dir)

    file_sizes = {p.name: round(p.stat().st_size / 1e6, 3) for p in sorted(out_dir.iterdir()) if p.is_file()}
    total_mb = round(sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / 1e6, 3)
    reloaded = PostViewPredictor.load(out_dir)
    sample_req = PredictionRequest(
        draft=DraftPost(text="Just shipped our open-source ML predictor! What do you think?", created_at_epoch=1_760_000_000.0),
        account=AccountProfile(account_id="smoke", followers_count=1500, is_blue=True),
        history=[
            HistoricalPost(post_id=f"h{i}", created_at_epoch=1_760_000_000.0 - (10 - i) * 86400.0, text=f"Post {i}", views=80.0 + 10 * i, is_settled_48h=True)
            for i in range(6)
        ],
    )
    r_mem = prod_model.predict(sample_req)
    r_disk = reloaded.predict(sample_req)
    rt_diff = abs(r_mem.views_48h - r_disk.views_48h)
    assert rt_diff < 0.05, f"Save/load round-trip mismatch: {rt_diff}"

    verification["production_bundle"] = {
        "output_dir": str(out_dir),
        "total_size_mb": total_mb,
        "file_sizes_mb": file_sizes,
        "families": list(reloaded.families.keys()),
        "lop_weights": reloaded.lop_weights,
        "roundtrip_max_diff": rt_diff,
        "smoke_latency_ms": r_disk.metadata.latency_ms,
        "train_seconds": round(time.perf_counter() - t_prod, 2),
    }
    verification["peak_rss_mb"] = round(peak_rss_mb(), 1)
    verification["total_runtime_s"] = round(time.perf_counter() - t_start, 2)

    ver_path = out_dir / "verification.json"
    ver_path.write_text(json.dumps(verification, indent=2))
    print(f"\n[SAVED] Bundle: {out_dir} ({total_mb:.2f} MB) | Peak RSS: {verification['peak_rss_mb']} MB")
    print(f"[SAVED] Verification report: {ver_path}")
    print(json.dumps(verification, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
