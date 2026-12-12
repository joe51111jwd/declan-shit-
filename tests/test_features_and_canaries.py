"""Zero-leakage feature extractor tests, 48h settlement gap canaries, and X physics checks."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from pydantic import ValidationError

from x_view_predictor.features import (
    SETTLEMENT_GAP_SECONDS,
    FollowerBandEBPrior,
    extract_features_batch,
    extract_features_single,
)
from x_view_predictor.models import PostViewPredictor
from x_view_predictor.schemas import AccountProfile, DraftPost, HistoricalPost, PredictionRequest


def test_draft_post_rejects_forbidden_outcome_keys() -> None:
    for bad_key in ("views", "likes", "reposts", "replies", "bookmarks", "impression_count"):
        with pytest.raises(ValidationError):
            DraftPost.model_validate({"text": "hello", bad_key: 42})


def test_48h_settlement_gap_and_future_mutation_isolation() -> None:
    """Mutating unsettled `(t_i - 48h, t_i)` views/likes OR future `t_j >= t_i` posts
    must yield EXACT `0.0` change across ALL extracted features!
    """
    t_now = 1_760_000_000.0

    def _build_req(gap_views: float, gap_likes: float, fut_views: float, fut_text: str) -> PredictionRequest:
        hist = [
            HistoricalPost(
                post_id=f"s_{i}",
                created_at_epoch=t_now - (12 - i) * 86400.0,
                text=f"Settled technical post {i} with https://example.com/{i}",
                post_type="original",
                has_media=(i % 2 == 0),
                media_kind="photo" if (i % 2 == 0) else "none",
                media_count=1 if (i % 2 == 0) else 0,
                is_settled_48h=True,
                views=60.0 + 25.0 * i,
                likes=5.0 + i,
            )
            for i in range(8)
        ]
        # Unsettled post inside (t_i - 48h, t_i) — EVEN IF caller maliciously sets is_settled_48h=True!
        hist.append(
            HistoricalPost(
                post_id="gap_post",
                created_at_epoch=t_now - 10.0 * 3600.0,
                text="Recent post published 10 hours ago",
                post_type="original",
                is_settled_48h=True,
                views=gap_views,
                likes=gap_likes,
                reposts=gap_likes,
            )
        )
        # Future post strictly after t_now
        hist.append(
            HistoricalPost(
                post_id="future_post",
                created_at_epoch=t_now + 600.0,
                text=fut_text,
                post_type="original",
                is_settled_48h=True,
                views=fut_views,
                likes=fut_views,
            )
        )
        return PredictionRequest(
            draft=DraftPost(post_id="d1", text="Shipping a clean update today!", post_type="original", created_at_epoch=t_now),
            account=AccountProfile(account_id="u1", handle="alice", followers_count=2000, is_blue=True),
            history=hist,
        )

    f_base = extract_features_single(_build_req(5.0, 0.0, 5.0, "normal"))
    f_gap_mut = extract_features_single(_build_req(999_999_999.0, 999_999.0, 5.0, "normal"))
    f_fut_mut = extract_features_single(_build_req(5.0, 0.0, 999_999_999.0, "MUTATED FUTURE @grok ???"))

    assert f_base["n_settled_all"] == 8.0
    assert f_base["n_unsettled_48h"] == 1.0  # gap_post counted for cadence, NOT outcomes!
    assert f_base["k_any_48h"] == 1.0

    for k, v0 in f_base.items():
        v_g = f_gap_mut[k]
        v_f = f_fut_mut[k]
        if math.isnan(v0):
            assert math.isnan(v_g), f"Gap mutation leaked NaN->finite in {k}"
            assert math.isnan(v_f), f"Future mutation leaked NaN->finite in {k}"
        else:
            assert v0 == v_g, f"48h settlement gap leak in {k}: {v0} vs {v_g}"
            assert v0 == v_f, f"Future mutation leak in {k}: {v0} vs {v_f}"


def test_x_physics_cliffs_and_url_question_bug_fix() -> None:
    t_now = 1_760_000_000.0
    acc = AccountProfile(account_id="u2", handle="builder", followers_count=1500)

    # 1. URL "?utm=" must NOT trigger has_real_question; actual prose "?" MUST trigger it
    f_utm = extract_features_single(
        PredictionRequest(
            draft=DraftPost(text="Read our blog https://example.com/post?utm_source=x&ref=1", created_at_epoch=t_now),
            account=acc,
        )
    )
    f_q = extract_features_single(
        PredictionRequest(
            draft=DraftPost(text="Read our blog https://example.com/post?utm=1 What do you think?", created_at_epoch=t_now),
            account=acc,
        )
    )
    assert f_utm["has_real_question"] == 0.0
    assert f_q["has_real_question"] == 1.0

    # 2. Leading "@" flop cliff vs safe ".@"
    f_at = extract_features_single(
        PredictionRequest(draft=DraftPost(text="@elonmusk check out this launch", created_at_epoch=t_now), account=acc)
    )
    f_dot_at = extract_features_single(
        PredictionRequest(draft=DraftPost(text=".@elonmusk check out this launch", created_at_epoch=t_now), account=acc)
    )
    assert f_at["starts_with_at"] == 1.0 and f_at["starts_with_dot_at"] == 0.0
    assert f_dot_at["starts_with_at"] == 0.0 and f_dot_at["starts_with_dot_at"] == 1.0

    # Fallback predictor must penalize leading "@" vs ".@"
    pred = PostViewPredictor()
    r_at = pred.predict(PredictionRequest(draft=DraftPost(text="@someone great point about systems", created_at_epoch=t_now), account=acc))
    r_dot = pred.predict(PredictionRequest(draft=DraftPost(text=".@someone great point about systems", created_at_epoch=t_now), account=acc))
    assert r_at.views_48h < r_dot.views_48h

    # 3. Self-thread continuation cliff (`author_thread_pos >= 2`)
    hist_thread = [
        HistoricalPost(
            post_id="conv_100",
            conversation_id="conv_100",
            created_at_epoch=t_now - 60.0,
            text="1/ Here is a thread about X algorithm physics.",
            post_type="original",
            is_settled_48h=False,
        )
    ]
    f_thread = extract_features_single(
        PredictionRequest(
            draft=DraftPost(
                post_id="conv_101",
                conversation_id="conv_100",
                in_reply_to_screen_name="builder",
                text="2/ Second tweet in self-thread.",
                post_type="reply",
                created_at_epoch=t_now,
            ),
            account=acc,
            history=hist_thread,
        )
    )
    assert f_thread["is_self_reply"] == 1.0
    assert f_thread["author_thread_pos"] == 2.0
    assert f_thread["is_thread_cont"] == 1.0


def test_cold_start_smooth_eb_shrinkage_no_45x_cliff() -> None:
    """Views predictions across 0..6 settled posts must transition smoothly with NO cliff at n=5."""
    pred = PostViewPredictor()
    t_now = 1_760_000_000.0
    preds_by_n: list[float] = []
    for n_hist in range(7):
        hist = [
            HistoricalPost(
                post_id=f"p{i}",
                created_at_epoch=t_now - (10 - i) * 86400.0,
                text="Steady creator post.",
                post_type="original",
                is_settled_48h=True,
                views=180.0,
            )
            for i in range(n_hist)
        ]
        req = PredictionRequest(
            draft=DraftPost(text="Steady creator post with solid details and value.", created_at_epoch=t_now),
            account=AccountProfile(account_id="cs_user", followers_count=500),
            history=hist,
        )
        preds_by_n.append(pred.predict(req).views_48h)

    # Strictly smooth monotonic EB transition from follower prior -> observed history (no 45x cliff at n=5!)
    for n_i in range(len(preds_by_n) - 1):
        assert preds_by_n[n_i + 1] > preds_by_n[n_i], f"Non-monotonic cold-start shrinkage: {preds_by_n}"
        ratio = preds_by_n[n_i + 1] / max(preds_by_n[n_i], 1.0)
        max_allowed = 3.0 if n_i == 0 else (1.30 if n_i == 4 else 2.0)
        assert ratio < max_allowed, f"Discontinuous jump at n={n_i}->{n_i + 1}: {preds_by_n}"


def test_batch_vs_single_feature_parity() -> None:
    """Batch extractor and single-request extractor must match to < 1e-4 across all columns."""
    t0 = 1_750_000_000.0
    rows = []
    for i in range(12):
        rows.append(
            {
                "post_id": f"p_{i}",
                "account_id": "acc_parity",
                "fold": 0,
                "created_at_epoch": t0 + i * 36.0 * 3600.0,  # 36h spacing exercises 48h settlement boundary!
                "created_at_utc": "2025-06-15T12:00:00+00:00",
                "text": f"Post #{i} testing parity with {'https://x.com/a' if i % 3 == 0 else 'prose'}?",
                "post_type": "original",
                "media_kind": "photo" if i % 2 == 0 else "none",
                "media_count": 1 if i % 2 == 0 else 0,
                "photo_count": 1 if i % 2 == 0 else 0,
                "video_count": 0,
                "gif_count": 0,
                "has_media": i % 2 == 0,
                "has_external_link": i % 3 == 0,
                "link_count": 1 if i % 3 == 0 else 0,
                "hashtag_count": 0,
                "mention_count": 0,
                "is_pinned": False,
                "lang": "en",
                "conversation_id": f"p_{i}",
                "in_reply_to_screen_name": None,
                "followers_count": 1200,
                "views": 40.0 + 30.0 * (i % 5) + 10.0 * i,
                "likes": 3.0 + i,
                "reposts": 1.0,
                "replies": 2.0,
                "quotes": 0.0,
                "bookmarks": 1.0,
            }
        )
    posts_df = pd.DataFrame(rows)
    accts_df = pd.DataFrame(
        [{"account_id": "acc_parity", "handle": "par_user", "followers_count": 1200, "following_count": 400, "is_blue": True, "user_created_year": 2020, "bio": "ML engineer"}]
    )
    prior = FollowerBandEBPrior().fit(posts_df)
    X_batch, names = extract_features_batch(posts_df, accounts_df=accts_df, prior=prior)

    # Check row 10 (has both settled posts <= t-48h AND unsettled post at t-36h!)
    i_chk = 10
    t_chk = float(posts_df["created_at_epoch"].iat[i_chk])
    hist = []
    for j in range(i_chk):
        r = posts_df.iloc[j]
        t_j = float(r["created_at_epoch"])
        settled = (t_chk - t_j) >= SETTLEMENT_GAP_SECONDS - 1e-6
        hist.append(
            HistoricalPost(
                post_id=str(r["post_id"]),
                created_at_epoch=t_j,
                text=str(r["text"]),
                post_type=str(r["post_type"]),
                media_kind=str(r["media_kind"]),
                media_count=int(r["media_count"]),
                has_media=bool(r["has_media"]),
                has_external_link=bool(r["has_external_link"]),
                link_count=int(r["link_count"]),
                hashtag_count=int(r["hashtag_count"]),
                mention_count=int(r["mention_count"]),
                lang=str(r["lang"]),
                conversation_id=str(r["conversation_id"]),
                is_settled_48h=settled,
                views=float(r["views"]) if settled else None,
                likes=float(r["likes"]) if settled else None,
                reposts=float(r["reposts"]) if settled else None,
                replies=float(r["replies"]) if settled else None,
                quotes=float(r["quotes"]) if settled else None,
                bookmarks=float(r["bookmarks"]) if settled else None,
            )
        )
    r_i = posts_df.iloc[i_chk]
    req = PredictionRequest(
        draft=DraftPost(
            post_id=str(r_i["post_id"]),
            text=str(r_i["text"]),
            post_type=str(r_i["post_type"]),
            created_at_epoch=t_chk,
            media_kind=str(r_i["media_kind"]),
            media_count=int(r_i["media_count"]),
            photo_count=int(r_i["photo_count"]),
            has_media=bool(r_i["has_media"]),
            has_external_link=bool(r_i["has_external_link"]),
            link_count=int(r_i["link_count"]),
            hashtag_count=int(r_i["hashtag_count"]),
            mention_count=int(r_i["mention_count"]),
            lang=str(r_i["lang"]),
            conversation_id=str(r_i["conversation_id"]),
        ),
        account=AccountProfile(
            account_id="acc_parity", handle="par_user", followers_count=1200, following_count=400, is_blue=True, user_created_year=2020, bio="ML engineer"
        ),
        history=hist,
    )
    f_single = extract_features_single(req, prior=prior)
    for col_j, name in enumerate(names):
        vb = float(X_batch[i_chk, col_j])
        vs = float(f_single[name])
        if math.isnan(vb) and math.isnan(vs):
            continue
        assert abs(vb - vs) / max(1.0, abs(vb)) < 1e-4, f"Parity mismatch on {name}: batch={vb} vs single={vs}"
