"""Optional zero-cost live target enricher (`fxtwitter`) and account history client adapters.

Design guarantees:
- ZERO hardcoded secrets or tokens (`TWITTERAPI_IO_KEY` read solely from environment).
- Strict timeouts (`1.5s` for `fxtwitter`) with graceful fallback returning the original input
  untouched on any network, DNS, timeout, or schema error.
- Strict 48-hour settlement gap tagging on fetched historical posts (`is_settled_48h`).
"""

from __future__ import annotations

import os
import re
import time
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from .features import SETTLEMENT_GAP_SECONDS
from .schemas import AccountProfile, HistoricalPost, PredictionRequest, TargetPostContext

_STATUS_ID_RE = re.compile(r"(?:x\.com|twitter\.com)/(?:[^/]+/)?status/(\d{10,22})", re.IGNORECASE)


def extract_status_id_from_url(url: str | None) -> str | None:
    """Extract numeric X status ID from a tweet URL, or None if not a valid status URL."""
    if not url:
        return None
    m = _STATUS_ID_RE.search(url.strip())
    return m.group(1) if m else None


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class FXTwitterEnricher:
    """Zero-cost live enricher for `reply_target.url` / `quote_target.url` via `api.fxtwitter.com`."""

    BASE_URL = "https://api.fxtwitter.com/2/status/{status_id}"

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        timeout_sec: float = 1.5,
        client: httpx.Client | None = None,
    ) -> None:
        self.enabled = _env_truthy("FXTWITTER_ENABLED", default=False) if enabled is None else bool(enabled)
        self.timeout_sec = float(timeout_sec)
        self._client = client

    def enrich_target(self, target: TargetPostContext | None) -> tuple[TargetPostContext | None, bool]:
        """Attempt to enrich `target` from `api.fxtwitter.com`; return `(target, did_enrich)`."""
        if not self.enabled or target is None:
            return target, False
        if target.author_followers is not None and target.created_at_epoch is not None:
            return target, False

        sid = target.post_id or extract_status_id_from_url(target.url)
        if not sid:
            return target, False

        url = self.BASE_URL.format(status_id=sid)
        try:
            if self._client is not None:
                resp = self._client.get(url, timeout=self.timeout_sec)
            else:
                with httpx.Client(timeout=self.timeout_sec, follow_redirects=True) as cli:
                    resp = cli.get(url, headers={"User-Agent": "x-view-predictor/1.0"})
            if resp.status_code != 200:
                return target, False
            payload = resp.json()
            tweet = payload.get("tweet") if isinstance(payload, dict) else None
            if not isinstance(tweet, dict):
                return target, False
            author = tweet.get("author") if isinstance(tweet.get("author"), dict) else {}

            created_ts = tweet.get("created_timestamp")
            enriched = target.model_copy(
                update={
                    "post_id": target.post_id or str(tweet.get("id") or sid),
                    "author_handle": target.author_handle or author.get("screen_name"),
                    "author_followers": (
                        target.author_followers
                        if target.author_followers is not None
                        else _safe_int(author.get("followers"))
                    ),
                    "author_is_blue": (
                        target.author_is_blue
                        if target.author_is_blue is not None
                        else (bool(author.get("verification")) if author.get("verification") is not None else None)
                    ),
                    "created_at_epoch": (
                        target.created_at_epoch
                        if target.created_at_epoch is not None
                        else (float(created_ts) if created_ts is not None else None)
                    ),
                    "text": target.text or tweet.get("text"),
                    "views": target.views if target.views is not None else _safe_int(tweet.get("views")),
                    "likes": target.likes if target.likes is not None else _safe_int(tweet.get("likes")),
                    "replies": target.replies if target.replies is not None else _safe_int(tweet.get("replies")),
                    "reposts": target.reposts if target.reposts is not None else _safe_int(tweet.get("retweets")),
                }
            )
            return enriched, True
        except Exception:
            return target, False

    def enrich_request(self, req: PredictionRequest) -> tuple[PredictionRequest, bool]:
        """Enrich `draft.reply_target` and/or `draft.quote_target` without mutating caller input."""
        if not self.enabled or (req.draft.reply_target is None and req.draft.quote_target is None):
            return req, False
        rt, did_r = self.enrich_target(req.draft.reply_target)
        qt, did_q = self.enrich_target(req.draft.quote_target)
        if not (did_r or did_q):
            return req, False
        new_draft = req.draft.model_copy(update={"reply_target": rt, "quote_target": qt})
        return req.model_copy(update={"draft": new_draft}), True


class AccountContextFetcher(Protocol):
    """Protocol for pluggable live X account & history fetchers."""

    def fetch_account_context(
        self, handle: str, *, max_posts: int = 50, now_epoch: float | None = None
    ) -> tuple[AccountProfile, list[HistoricalPost]]: ...


class TwitterAPIIOClient:
    """Cached client for `twitterapi.io` reading `TWITTERAPI_IO_KEY` strictly from env."""

    BASE_URL = "https://api.twitterapi.io/twitter"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        cache_ttl_sec: float = 900.0,
        timeout_sec: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("TWITTERAPI_IO_KEY", "")
        self.cache_ttl_sec = float(cache_ttl_sec)
        self.timeout_sec = float(timeout_sec)
        self._client = client
        self._cache: dict[str, tuple[float, AccountProfile, list[HistoricalPost]]] = {}

    def _headers(self) -> dict[str, str]:
        if not self._api_key:
            raise RuntimeError("TWITTERAPI_IO_KEY environment variable is not set.")
        return {"X-API-Key": self._api_key}

    def fetch_account_context(
        self,
        handle: str,
        *,
        max_posts: int = 50,
        now_epoch: float | None = None,
    ) -> tuple[AccountProfile, list[HistoricalPost]]:
        clean_h = handle.strip().lstrip("@").lower()
        t_now = float(now_epoch) if now_epoch is not None else time.time()
        cached = self._cache.get(clean_h)
        if cached is not None and (t_now - cached[0]) <= self.cache_ttl_sec:
            return cached[1], list(cached[2])

        headers = self._headers()
        if self._client is not None:
            u_resp = self._client.get(f"{self.BASE_URL}/user/info", params={"userName": clean_h}, headers=headers, timeout=self.timeout_sec)
            p_resp = self._client.get(f"{self.BASE_URL}/user/last_tweets", params={"userName": clean_h}, headers=headers, timeout=self.timeout_sec)
        else:
            with httpx.Client(timeout=self.timeout_sec) as cli:
                u_resp = cli.get(f"{self.BASE_URL}/user/info", params={"userName": clean_h}, headers=headers)
                p_resp = cli.get(f"{self.BASE_URL}/user/last_tweets", params={"userName": clean_h}, headers=headers)

        u_resp.raise_for_status()
        p_resp.raise_for_status()
        u_data = (u_resp.json() or {}).get("data") or {}
        raw_tweets = ((p_resp.json() or {}).get("data") or {}).get("tweets") or []

        account = AccountProfile(
            account_id=str(u_data.get("id") or clean_h),
            handle=str(u_data.get("userName") or clean_h),
            followers_count=_safe_int(u_data.get("followers")),
            following_count=_safe_int(u_data.get("following")),
            statuses_count=_safe_int(u_data.get("statusesCount")),
            listed_count=_safe_int(u_data.get("listedCount")),
            is_blue=bool(u_data.get("isBlueVerified")) if u_data.get("isBlueVerified") is not None else None,
            bio=u_data.get("description"),
            display_name=u_data.get("name"),
        )

        history: list[HistoricalPost] = []
        for tw in raw_tweets[:max_posts]:
            if not isinstance(tw, dict):
                continue
            if tw.get("retweeted_tweet") is not None:
                continue
            ts_j = _parse_twitter_date(tw.get("createdAt"))
            if ts_j is None or ts_j >= t_now:
                continue
            settled = (t_now - ts_j) >= SETTLEMENT_GAP_SECONDS
            pt = "reply" if tw.get("isReply") else ("quote" if tw.get("quoted_tweet") else "original")
            history.append(
                HistoricalPost(
                    post_id=str(tw.get("id") or ""),
                    created_at_epoch=ts_j,
                    created_at_utc=datetime.fromtimestamp(ts_j, tz=UTC).isoformat(),
                    text=str(tw.get("text") or ""),
                    post_type=pt,
                    is_settled_48h=settled,
                    views=float(tw["viewCount"]) if (settled and tw.get("viewCount") is not None) else None,
                    views_horizon_hours=48.0 if settled else None,
                    likes=float(tw["likeCount"]) if (settled and tw.get("likeCount") is not None) else None,
                    reposts=float(tw["retweetCount"]) if (settled and tw.get("retweetCount") is not None) else None,
                    replies=float(tw["replyCount"]) if (settled and tw.get("replyCount") is not None) else None,
                    quotes=float(tw["quoteCount"]) if (settled and tw.get("quoteCount") is not None) else None,
                    bookmarks=float(tw["bookmarkCount"]) if (settled and tw.get("bookmarkCount") is not None) else None,
                )
            )
        history.sort(key=lambda p: p.created_at_epoch or 0.0)
        self._cache[clean_h] = (t_now, account, history)
        return account, history


def _safe_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_twitter_date(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(raw.strip(), fmt).timestamp()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
