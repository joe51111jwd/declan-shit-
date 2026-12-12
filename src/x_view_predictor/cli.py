"""Command-line interface for `x-view-predictor`.

Subcommands:
- `predict`: Predict 48h/24h/7d views & quantiles for a draft post.
- `benchmark`: Evaluate predictor vs Sprout baseline on a parquet dataset.
- `train`: Fit and save a compact production bundle to disk.
- `verify-canaries`: Run zero-leakage verification canaries (48h gap & future mutation).
- `serve`: Launch the FastAPI HTTP server via Uvicorn.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import SETTLEMENT_GAP_SECONDS
from .math_decoder import evaluate_predictions
from .models import PostViewPredictor
from .schemas import (
    AccountProfile,
    DraftPost,
    HistoricalPost,
    PredictionRequest,
    SproutScoreInput,
    from_sprout_score_input,
    to_sprout_post_score,
)


def _load_or_fallback(model_dir: str | None) -> PostViewPredictor:
    if model_dir and (Path(model_dir) / "manifest.json").exists():
        return PostViewPredictor.load(model_dir)
    default = Path("artifacts/production_bundle")
    if model_dir is None and (default / "manifest.json").exists():
        return PostViewPredictor.load(default)
    return PostViewPredictor()


def _cmd_predict(args: argparse.Namespace) -> int:
    pred = _load_or_fallback(args.model_dir)
    past_views = [float(x.strip()) for x in args.past_views.split(",") if x.strip()] if args.past_views else []
    inp = SproutScoreInput(
        text=args.text,
        followers=args.followers,
        media_kind=args.media_kind,
        photo_count=args.photo_count,
        past_views=past_views,
        pinned=args.pinned,
        trend_match=args.trend_match,
    )
    req = from_sprout_score_input(inp)
    if args.post_type != "original":
        req = req.model_copy(update={"draft": req.draft.model_copy(update={"post_type": args.post_type})})
    resp = pred.predict(req)
    if args.sprout:
        out: dict[str, Any] = to_sprout_post_score(resp, req)
        out["prediction"] = resp.model_dump()
    else:
        out = resp.model_dump()
    print(json.dumps(out, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    posts_df = pd.read_parquet(args.posts)
    accounts_df = pd.read_parquet(args.accounts) if args.accounts else None
    t0 = time.perf_counter()
    pred = PostViewPredictor(
        enable_nlp=not args.no_nlp,
        enable_neural=not args.no_neural,
        enable_copula=not args.no_copula,
        enable_xgb=not args.no_xgb,
    )
    pred.fit(posts_df, accounts_df=accounts_df)
    out_dir = pred.save(args.output_dir)
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "bundle_mb": round(total_bytes / 1e6, 2),
                "families": list(pred.families.keys()),
                "lop_weights": pred.lop_weights,
                "train_seconds": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify_canaries(args: argparse.Namespace) -> int:
    pred = _load_or_fallback(args.model_dir)
    now = 1_760_000_000.0

    # Construct synthetic request with settled history, unsettled 48h gap posts, AND future posts
    def _make_req(gap_views: float, future_views: float, future_text: str) -> PredictionRequest:
        hist = [
            HistoricalPost(
                post_id=f"s_{i}",
                created_at_epoch=now - (10 - i) * 86400.0,
                text=f"Settled post number {i} sharing engineering insights.",
                post_type="original",
                is_settled_48h=True,
                views=50.0 + 15.0 * i,
                likes=4.0 + i,
            )
            for i in range(6)
        ]
        # Unsettled post inside (t_i - 48h, t_i)
        hist.append(
            HistoricalPost(
                post_id="gap_1",
                created_at_epoch=now - 12.0 * 3600.0,
                text="Recent unsettled post inside 48h window.",
                post_type="original",
                is_settled_48h=False,
                views=gap_views,
                likes=gap_views,
            )
        )
        # Future post strictly > t_i
        hist.append(
            HistoricalPost(
                post_id="fut_1",
                created_at_epoch=now + 3600.0,
                text=future_text,
                post_type="original",
                is_settled_48h=True,
                views=future_views,
                likes=future_views,
            )
        )
        return PredictionRequest(
            draft=DraftPost(
                post_id="target_1",
                text="Testing leak-free pre-publication inference?",
                post_type="original",
                created_at_epoch=now,
            ),
            account=AccountProfile(account_id="canary_acct", followers_count=1200, is_blue=True),
            history=hist,
        )

    r_base = pred.predict(_make_req(gap_views=10.0, future_views=20.0, future_text="normal future"))
    r_gap = pred.predict(_make_req(gap_views=999_999_999.0, future_views=20.0, future_text="normal future"))
    r_fut = pred.predict(_make_req(gap_views=10.0, future_views=999_999_999.0, future_text="MUTATED FUTURE @grok ???"))

    diff_gap = abs(r_gap.views_48h - r_base.views_48h)
    diff_fut = abs(r_fut.views_48h - r_base.views_48h)
    passed = (diff_gap == 0.0) and (diff_fut == 0.0)
    print(
        json.dumps(
            {
                "passed": passed,
                "mode": r_base.metadata.mode,
                "settlement_gap_max_diff": diff_gap,
                "future_mutation_max_diff": diff_fut,
                "latency_ms": r_base.metadata.latency_ms,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    pred = _load_or_fallback(args.model_dir)
    posts_df = pd.read_parquet(args.posts)
    if args.max_rows and len(posts_df) > args.max_rows:
        posts_df = posts_df.iloc[: args.max_rows].reset_index(drop=True)

    y_true: list[float] = []
    y_pred: list[float] = []
    accs: list[str] = []
    lats: list[float] = []

    by_acc = {k: g.sort_values("created_at_epoch").reset_index(drop=True) for k, g in posts_df.groupby("account_id", sort=False)}
    for acc_id, g in by_acc.items():
        if len(g) < 6:
            continue
        i = len(g) - 1
        t_i = float(g["created_at_epoch"].iat[i])
        hist: list[HistoricalPost] = []
        for j in range(i):
            t_j = float(g["created_at_epoch"].iat[j])
            settled = (t_i - t_j) >= SETTLEMENT_GAP_SECONDS
            hist.append(
                HistoricalPost(
                    post_id=str(g["post_id"].iat[j]),
                    created_at_epoch=t_j,
                    text=str(g["text"].iat[j]) if "text" in g.columns and pd.notna(g["text"].iat[j]) else "",
                    post_type=str(g["post_type"].iat[j]),
                    is_settled_48h=settled,
                    views=float(g["views"].iat[j]) if settled else None,
                )
            )
        fol = g["followers_count"].iat[i] if "followers_count" in g.columns else None
        req = PredictionRequest(
            draft=DraftPost(
                post_id=str(g["post_id"].iat[i]),
                text=str(g["text"].iat[i]) if "text" in g.columns and pd.notna(g["text"].iat[i]) else "",
                post_type=str(g["post_type"].iat[i]),
                created_at_epoch=t_i,
            ),
            account=AccountProfile(
                account_id=str(acc_id),
                followers_count=int(fol) if (fol is not None and math.isfinite(float(fol))) else None,
            ),
            history=hist,
        )
        resp = pred.predict(req)
        y_true.append(float(g["views"].iat[i]))
        y_pred.append(resp.views_48h)
        accs.append(str(acc_id))
        lats.append(resp.metadata.latency_ms)

    metrics = evaluate_predictions(y_true, y_pred, account_ids=accs)
    metrics["latency_ms_p50"] = float(np.median(lats)) if lats else 0.0
    print(json.dumps(metrics, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    app = create_app(model_dir=args.model_dir)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="x-view-predictor", description="Distributional X Post View Predictor CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Predict 48h/24h/7d views for a draft post")
    p_pred.add_argument("--text", required=True)
    p_pred.add_argument("--followers", type=float, default=None)
    p_pred.add_argument("--media-kind", choices=["photo", "video", "gif"], default=None)
    p_pred.add_argument("--photo-count", type=int, default=None)
    p_pred.add_argument("--past-views", default="", help="Comma-separated oldest-first settled view counts")
    p_pred.add_argument("--post-type", choices=["original", "quote", "reply"], default="original")
    p_pred.add_argument("--pinned", action="store_true")
    p_pred.add_argument("--trend-match", action="store_true")
    p_pred.add_argument("--sprout", action="store_true", help="Include legacy Sprout PostScore fields")
    p_pred.add_argument("--model-dir", default=None)
    p_pred.set_defaults(func=_cmd_predict)

    p_tr = sub.add_parser("train", help="Train and export a production bundle")
    p_tr.add_argument("--posts", required=True, help="Path to sorted posts.parquet")
    p_tr.add_argument("--accounts", default=None, help="Optional accounts.parquet")
    p_tr.add_argument("--output-dir", default="artifacts/production_bundle")
    p_tr.add_argument("--no-nlp", action="store_true")
    p_tr.add_argument("--no-neural", action="store_true")
    p_tr.add_argument("--no-copula", action="store_true")
    p_tr.add_argument("--no-xgb", action="store_true")
    p_tr.set_defaults(func=_cmd_train)

    p_can = sub.add_parser("verify-canaries", help="Run zero-leakage mutation canaries")
    p_can.add_argument("--model-dir", default=None)
    p_can.set_defaults(func=_cmd_verify_canaries)

    p_bm = sub.add_parser("benchmark", help="Run live single-request benchmark on a parquet file")
    p_bm.add_argument("--posts", required=True)
    p_bm.add_argument("--model-dir", default=None)
    p_bm.add_argument("--max-rows", type=int, default=2000)
    p_bm.set_defaults(func=_cmd_benchmark)

    p_srv = sub.add_parser("serve", help="Run FastAPI server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--model-dir", default=None)
    p_srv.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
