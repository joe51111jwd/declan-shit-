"""End-to-end integration tests: train -> save/load -> predict -> Sprout adapter -> FastAPI -> Enricher -> CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from x_view_predictor import (
    AccountProfile,
    DraftPost,
    HistoricalPost,
    PostViewPredictor,
    PredictionRequest,
    SproutScoreInput,
    TargetPostContext,
    from_sprout_score_input,
    to_sprout_post_score,
)
from x_view_predictor.api import create_app
from x_view_predictor.cli import main as cli_main
from x_view_predictor.enricher import FXTwitterEnricher, extract_status_id_from_url

REAL_AVP_POSTS = Path("/home/antigravity/data/processed/avp_tech/posts.parquet")
REAL_AVP_ACCTS = Path("/home/antigravity/data/processed/avp_tech/accounts.parquet")


def _load_e2e_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use a real slice of `avp_tech` when mounted locally; portable multi-account slice in CI."""
    if REAL_AVP_POSTS.exists() and REAL_AVP_ACCTS.exists():
        posts = pd.read_parquet(REAL_AVP_POSTS)
        accts = pd.read_parquet(REAL_AVP_ACCTS)
        keep_accts = accts["account_id"].unique()[:18]
        return posts[posts["account_id"].isin(keep_accts)].reset_index(drop=True), accts[accts["account_id"].isin(keep_accts)].reset_index(drop=True)

    # Portable deterministic multi-account CI fixture (never used for published benchmark metrics)
    rng = np.random.default_rng(7)
    rows = []
    accts_rows = []
    t0 = 1_750_000_000.0
    for a_i in range(12):
        aid = f"ci_acc_{a_i}"
        fol = int(100 * (a_i + 1))
        base = 25.0 * (a_i + 1)
        accts_rows.append({"account_id": aid, "handle": f"user_{a_i}", "followers_count": fol, "following_count": 300, "is_blue": a_i % 2 == 0, "user_created_year": 2021, "bio": "Engineering and AI"})
        for p_i in range(18):
            is_vid = p_i % 4 == 0
            rows.append(
                {
                    "post_id": f"{aid}_{p_i}",
                    "account_id": aid,
                    "fold": a_i % 5,
                    "created_at_epoch": t0 + p_i * 72.0 * 3600.0,
                    "created_at_utc": "2025-06-15T12:00:00+00:00",
                    "text": f"Shipping feature {p_i} for project {a_i} with details {'?' if p_i % 2 == 0 else '!'}",
                    "post_type": "original",
                    "media_kind": "video" if is_vid else "none",
                    "media_count": 1 if is_vid else 0,
                    "photo_count": 0,
                    "video_count": 1 if is_vid else 0,
                    "gif_count": 0,
                    "has_media": is_vid,
                    "has_external_link": p_i % 5 == 0,
                    "link_count": 1 if p_i % 5 == 0 else 0,
                    "hashtag_count": 0,
                    "mention_count": 0,
                    "is_pinned": False,
                    "lang": "en",
                    "conversation_id": f"{aid}_{p_i}",
                    "in_reply_to_screen_name": None,
                    "followers_count": fol,
                    "views": float(max(5.0, base * (1.3 if is_vid else 1.0) * rng.lognormal(0.0, 0.45))),
                    "likes": 4.0,
                    "reposts": 1.0,
                    "replies": 1.0,
                    "quotes": 0.0,
                    "bookmarks": 1.0,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(accts_rows)


def test_train_save_load_predict_and_fastapi_e2e(tmp_path: Path) -> None:
    posts_df, accts_df = _load_e2e_dataset()
    predictor = PostViewPredictor(enable_nlp=True, enable_neural=True, enable_copula=True, enable_xgb=True, seed=42)
    predictor.fit(posts_df, accounts_df=accts_df, val_account_frac=0.25)

    assert predictor.fitted
    assert {"lgbm_mm", "lgbm_asym_flop", "xgb_mm_asym", "copula_tta"}.issubset(predictor.families.keys())
    assert abs(sum(predictor.lop_weights.values()) - 1.0) < 1e-6

    bundle_dir = tmp_path / "bundle"
    predictor.save(bundle_dir)
    assert (bundle_dir / "manifest.json").exists()
    assert (bundle_dir / "trees.joblib").exists()

    reloaded = PostViewPredictor.load(bundle_dir)

    # Single-post prediction + save/load numerical parity + latency < 200 ms
    t_now = 1_760_000_000.0
    req = PredictionRequest(
        draft=DraftPost(
            text="Just open-sourced our fast distributional view predictor! How would you test it?",
            post_type="original",
            created_at_epoch=t_now,
            media_kind="photo",
            photo_count=2,
            has_media=True,
        ),
        account=AccountProfile(account_id="test_u", handle="tester", followers_count=1800, is_blue=True, bio="ML systems builder"),
        history=[
            HistoricalPost(
                post_id=f"h_{i}",
                created_at_epoch=t_now - (12 - i) * 86400.0,
                text=f"Past post {i} about building reliable ML systems.",
                post_type="original",
                is_settled_48h=True,
                views=120.0 + 20.0 * i,
                likes=8.0,
            )
            for i in range(6)
        ],
    )
    resp_orig = predictor.predict(req)
    resp_disk = reloaded.predict(req)

    assert resp_disk.metadata.mode == "ensemble"
    assert abs(resp_orig.views_48h - resp_disk.views_48h) < 0.05
    assert resp_disk.views_48h > 0.0
    assert resp_disk.quantiles_48h.p10 <= resp_disk.quantiles_48h.p25 <= resp_disk.quantiles_48h.p50 <= resp_disk.quantiles_48h.p75 <= resp_disk.quantiles_48h.p90
    assert 0.0 <= resp_disk.breakout_prob <= 1.0
    assert 0.0 <= resp_disk.flop_risk_prob <= 1.0
    assert resp_disk.metadata.latency_ms < 200.0

    # Legacy Sprout adapter round-trip
    sprout_in = SproutScoreInput(
        text="Testing Sprout compatibility adapter?",
        followers=1200,
        hasMedia=True,
        pastViews=[50, 75, 90, 110, 85, 130],
    )
    req_sp = from_sprout_score_input(sprout_in)
    resp_sp = reloaded.predict(req_sp)
    post_score = to_sprout_post_score(resp_sp, req_sp)
    assert post_score["anchor"] == "history"
    assert post_score["historyPosts"] == 6
    assert post_score["views24h"] >= 1 and post_score["views7d"] >= post_score["views24h"]

    # FastAPI TestClient verification (/health, /predict, /predict/sprout)
    app = create_app(predictor=reloaded)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["mode"] == "ensemble"

    r_pred = client.post("/predict", json=req.model_dump())
    assert r_pred.status_code == 200
    body_pred = r_pred.json()
    assert abs(body_pred["views_48h"] - resp_disk.views_48h) < 0.05

    r_sp = client.post("/predict/sprout", json=sprout_in.model_dump(by_alias=True))
    assert r_sp.status_code == 200
    body_sp = r_sp.json()
    assert "views24h" in body_sp and "views7d" in body_sp and "prediction" in body_sp


def test_fxtwitter_enricher_offline_graceful_fallback_and_mock_success() -> None:
    assert extract_status_id_from_url("https://x.com/user/status/1899999999999999999") == "1899999999999999999"
    assert extract_status_id_from_url("https://example.com/not-a-tweet") is None

    # 1. Timeout / network failure must fall back cleanly with did_enrich=False
    def _fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("simulated offline timeout")

    fail_client = httpx.Client(transport=httpx.MockTransport(_fail_handler))
    enricher_fail = FXTwitterEnricher(enabled=True, timeout_sec=0.5, client=fail_client)
    tgt = TargetPostContext(url="https://x.com/alice/status/1899999999999999999")
    req = PredictionRequest(draft=DraftPost(text="Great thread!", post_type="reply", reply_target=tgt))
    req_out, did_enrich = enricher_fail.enrich_request(req)
    assert not did_enrich
    assert req_out.draft.reply_target is not None
    assert req_out.draft.reply_target.author_followers is None

    # 2. Successful response enriches author_followers & created_at_epoch cleanly
    def _ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tweet": {
                    "id": "1899999999999999999",
                    "text": "Original viral post",
                    "created_timestamp": 1_759_999_000,
                    "views": 50000,
                    "author": {"screen_name": "alice", "followers": 18500, "verification": True},
                }
            },
        )

    ok_client = httpx.Client(transport=httpx.MockTransport(_ok_handler))
    enricher_ok = FXTwitterEnricher(enabled=True, timeout_sec=1.5, client=ok_client)
    req_enr, did_ok = enricher_ok.enrich_request(req)
    assert did_ok
    assert req_enr.draft.reply_target is not None
    assert req_enr.draft.reply_target.author_followers == 18500
    assert req_enr.draft.reply_target.author_is_blue is True


def test_cli_verify_canaries_and_predict(capsys: object) -> None:
    rc_can = cli_main(["verify-canaries"])
    assert rc_can == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    parsed = json.loads(captured.out)
    assert parsed["passed"] is True
    assert parsed["settlement_gap_max_diff"] == 0.0
    assert parsed["future_mutation_max_diff"] == 0.0

    rc_pred = cli_main(["predict", "--text", "Hello world from CLI!", "--followers", "1200", "--past-views", "40,65,80"])
    assert rc_pred == 0
    out_pred = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_pred["views_48h"] > 0
    assert "quantiles_48h" in out_pred
    assert sys.version_info >= (3, 12)
