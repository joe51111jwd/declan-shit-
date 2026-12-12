"""Canonical Pydantic v2 schemas and Sprout legacy adapters for pre-publication view prediction.

Enforces strict schema-level zero-leak isolation on `DraftPost`: any attempt to pass
post-publication outcome metrics (`views`, `likes`, `reposts`, `replies`, `quotes`, `bookmarks`)
on a draft post raises a `ValidationError`.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from .math_decoder import HORIZON_7D_RATIO, HORIZON_24H_RATIO

FORBIDDEN_OUTCOME_KEYS: frozenset[str] = frozenset(
    {
        "views",
        "likes",
        "reposts",
        "retweets",
        "replies",
        "quotes",
        "bookmarks",
        "view_count",
        "like_count",
        "retweet_count",
        "reply_count",
        "quote_count",
        "bookmark_count",
        "impression_count",
    }
)


def parse_epoch(epoch: float | None, iso_utc: str | None, default: float | None = None) -> float:
    """Resolve a numeric Unix timestamp in seconds from explicit epoch or ISO-8601 UTC string."""
    if epoch is not None and math.isfinite(float(epoch)):
        return float(epoch)
    if iso_utc:
        try:
            return datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return float(time.time()) if default is None else float(default)


class MediaAttachment(BaseModel):
    """Pre-publication attachment metadata."""

    kind: Literal["none", "photo", "video", "gif", "poll"] = "none"
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    alt_text: str | None = None


class TargetPostContext(BaseModel):
    """Context for a parent post being replied to or quoted (exists strictly before `t_i`)."""

    url: str | None = None
    post_id: str | None = None
    author_handle: str | None = None
    author_followers: int | None = None
    author_is_blue: bool | None = None
    created_at_utc: str | None = None
    created_at_epoch: float | None = None
    text: str | None = None
    views: int | None = None
    likes: int | None = None
    replies: int | None = None
    reposts: int | None = None


class DraftPost(BaseModel):
    """Pre-publication draft post contract. Strictly forbids post-publication outcome fields."""

    model_config = ConfigDict(extra="ignore")

    post_id: str | None = None
    text: str = ""
    post_type: Literal["original", "quote", "reply", "thread_root", "thread_continuation"] = "original"
    scheduled_at_utc: str | None = None
    created_at_epoch: float | None = None
    media_kind: Literal["none", "photo", "video", "gif", "poll"] | None = None
    media: list[MediaAttachment] = Field(default_factory=list)
    media_count: int | None = None
    photo_count: int | None = None
    video_count: int | None = None
    gif_count: int | None = None
    has_media: bool | None = None
    has_external_link: bool | None = None
    link_count: int | None = None
    hashtag_count: int | None = None
    mention_count: int | None = None
    is_pinned: bool = False
    lang: str | None = None
    in_reply_to_screen_name: str | None = None
    conversation_id: str | None = None
    referenced_tweet_id: str | None = None
    reply_target: TargetPostContext | None = None
    quote_target: TargetPostContext | None = None
    trend_match: bool = False

    @model_validator(mode="before")
    @classmethod
    def _reject_forbidden_outcome_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            leaked = FORBIDDEN_OUTCOME_KEYS & set(data.keys())
            if leaked:
                raise ValueError(
                    f"DraftPost forbids post-publication outcome fields: {sorted(leaked)}"
                )
        return data


class AccountProfile(BaseModel):
    """Pre-publication author metadata."""

    account_id: str = "anonymous"
    handle: str | None = None
    followers_count: int | None = None
    following_count: int | None = None
    statuses_count: int | None = None
    listed_count: int | None = None
    is_blue: bool | None = None
    is_verified: bool | None = None
    user_created_year: int | None = None
    bio: str | None = None
    display_name: str | None = None


class HistoricalPost(BaseModel):
    """Historical post from the same account.

    Outcomes (`views`, `likes`, etc.) are ONLY read when `t_j <= t_i - 48h` AND
    `is_settled_48h` is not False; unsettled posts in `(t_i - 48h, t_i)` are automatically
    outcome-masked inside the feature extractor while retaining timestamps/text for cadence.
    """

    post_id: str | None = None
    created_at_utc: str | None = None
    created_at_epoch: float | None = None
    text: str = ""
    post_type: str = "original"
    is_repost_of_other: bool = False
    media_kind: str | None = "none"
    media_count: int = 0
    photo_count: int | None = None
    video_count: int | None = None
    gif_count: int | None = None
    has_media: bool | None = None
    has_external_link: bool | None = None
    link_count: int | None = None
    hashtag_count: int | None = None
    mention_count: int | None = None
    is_pinned: bool = False
    lang: str | None = None
    conversation_id: str | None = None
    in_reply_to_screen_name: str | None = None
    referenced_tweet_id: str | None = None
    is_settled_48h: bool | None = None
    views: float | None = None
    views_horizon_hours: float | None = None
    likes: float | None = None
    reposts: float | None = None
    replies: float | None = None
    quotes: float | None = None
    bookmarks: float | None = None


class LiveContext(BaseModel):
    """Optional strictly causal real-time signals fetched prior to publication."""

    topic_velocity_6h: float | None = None
    topic_velocity_24h: float | None = None
    trend_match: bool | None = None
    fetched_at_utc: str | None = None


class PredictionRequest(BaseModel):
    """Canonical pre-publication view prediction request."""

    draft: DraftPost
    account: AccountProfile = Field(default_factory=AccountProfile)
    history: list[HistoricalPost] = Field(default_factory=list)
    context: LiveContext | None = None


class Quantiles48h(BaseModel):
    """Calibrated 48-hour predictive quantiles."""

    p10: float
    p25: float
    p50: float
    p75: float
    p90: float


class FactorAttribution(BaseModel):
    """Human-readable factor explaining why a draft shifts above or below baseline."""

    id: str
    label: str
    direction: Literal["positive", "negative", "neutral"]
    impact_log: float
    lift: float


class PredictionMetadata(BaseModel):
    """Diagnostic & operational metadata returned with every prediction."""

    model_version: str = "1.0.0"
    mode: Literal["ensemble", "fallback_eb"] = "fallback_eb"
    families_used: list[str] = Field(default_factory=list)
    n_settled_same: int = 0
    n_settled_all: int = 0
    n_unsettled_48h: int = 0
    latency_ms: float = 0.0
    nlp_backend: str = "none"
    enriched_target: bool = False


class PredictionResponse(BaseModel):
    """Canonical distributional view prediction response."""

    views_48h: float = Field(description="Exact 1/max(Y,10) Bayes-optimal 48h view prediction")
    views_48h_median: float = Field(description="Conditional median (p50) 48h views")
    views_24h: float = Field(description="24h view estimate via X 8h-half-life saturation (0.89x 48h)")
    views_7d: float = Field(description="7d view estimate via X saturation curve (1.04x 48h)")
    quantiles_48h: Quantiles48h
    uncertainty_sigma_left: float
    uncertainty_sigma_right: float
    breakout_prob: float = Field(ge=0.0, le=1.0)
    flop_risk_prob: float = Field(ge=0.0, le=1.0)
    account_baseline_48h: float
    content_lift: float
    top_factors: list[FactorAttribution] = Field(default_factory=list)
    metadata: PredictionMetadata = Field(default_factory=PredictionMetadata)


class SproutScoreInput(BaseModel):
    """Drop-in schema matching legacy `ScoreInput` from `sprout-post-predictor-only.ts`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    text: str = ""
    followers: float | None = None
    has_media: bool | None = Field(default=None, validation_alias=AliasChoices("hasMedia", "has_media"))
    media_kind: Literal["photo", "video", "gif", "poll"] | None = Field(
        default=None, validation_alias=AliasChoices("mediaKind", "media_kind")
    )
    photo_count: int | None = Field(default=None, validation_alias=AliasChoices("photoCount", "photo_count"))
    past_views: list[float] | None = Field(default=None, validation_alias=AliasChoices("pastViews", "past_views"))
    local_hour: int | None = Field(default=None, validation_alias=AliasChoices("localHour", "local_hour"))
    pinned: bool = False
    trend_match: bool = Field(default=False, validation_alias=AliasChoices("trendMatch", "trend_match"))


def from_sprout_score_input(
    inp: SproutScoreInput | dict[str, Any],
    *,
    now_epoch: float | None = None,
) -> PredictionRequest:
    """Convert a legacy Sprout `ScoreInput` into a canonical `PredictionRequest`.

    Maps `pastViews` (oldest-first settled original views) to strictly settled historical posts
    spaced 24 hours apart ending at `t_now - 72h` so every entry strictly respects the 48h gap.
    """
    parsed = inp if isinstance(inp, SproutScoreInput) else SproutScoreInput.model_validate(inp)
    t_now = float(now_epoch) if now_epoch is not None else float(time.time())
    if parsed.local_hour is not None and 0 <= parsed.local_hour <= 23:
        dt_now = datetime.fromtimestamp(t_now, tz=UTC).replace(hour=parsed.local_hour, minute=0, second=0, microsecond=0)
        t_now = dt_now.timestamp()

    # Resolve media kind properly (fixes legacy bug where hasMedia was ignored when mediaKind omitted)
    resolved_mk: Literal["none", "photo", "video", "gif", "poll"] = "none"
    if parsed.media_kind is not None:
        resolved_mk = parsed.media_kind
    elif parsed.has_media:
        resolved_mk = "photo"
    has_med = resolved_mk != "none" or bool(parsed.has_media)
    p_cnt = (parsed.photo_count if parsed.photo_count is not None else 1) if resolved_mk == "photo" else 0
    v_cnt = 1 if resolved_mk == "video" else 0
    g_cnt = 1 if resolved_mk == "gif" else 0
    m_cnt = max(p_cnt + v_cnt + g_cnt, 1 if has_med else 0)

    valid_past = [
        float(v)
        for v in (parsed.past_views or [])
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0
    ]
    n_p = len(valid_past)
    history: list[HistoricalPost] = []
    # Space past posts 1 day apart, newest at t_now - 72h (strictly > 48h settled!)
    for i, v in enumerate(valid_past):
        age_days = 3.0 + float(n_p - 1 - i)
        t_j = t_now - age_days * 86400.0
        # Convert legacy 7d views gently to 48h scale (1/1.04)
        v48 = max(0.0, v / HORIZON_7D_RATIO)
        history.append(
            HistoricalPost(
                post_id=f"legacy_hist_{i}",
                created_at_epoch=t_j,
                created_at_utc=datetime.fromtimestamp(t_j, tz=UTC).isoformat(),
                text="",
                post_type="original",
                is_settled_48h=True,
                views=v48,
                views_horizon_hours=48.0,
            )
        )

    fol_clean: int | None = None
    if parsed.followers is not None and math.isfinite(float(parsed.followers)):
        fol_clean = max(0, int(round(float(parsed.followers))))

    return PredictionRequest(
        draft=DraftPost(
            text=parsed.text,
            post_type="original",
            created_at_epoch=t_now,
            scheduled_at_utc=datetime.fromtimestamp(t_now, tz=UTC).isoformat(),
            media_kind=resolved_mk,
            media_count=m_cnt,
            photo_count=p_cnt,
            video_count=v_cnt,
            gif_count=g_cnt,
            has_media=has_med,
            is_pinned=parsed.pinned,
            trend_match=parsed.trend_match,
        ),
        account=AccountProfile(account_id="sprout_legacy", followers_count=fol_clean),
        history=history,
        context=LiveContext(trend_match=parsed.trend_match) if parsed.trend_match else None,
    )


def _safe_follower_tier(followers: int | float | None) -> str:
    if followers is None or not math.isfinite(float(followers)):
        return "under 100 followers"
    c = max(0.0, float(followers))
    if c < 100:
        return "under 100 followers"
    if c < 1_000:
        return "100 to 1,000 followers"
    if c < 10_000:
        return "1,000 to 10,000 followers"
    if c < 100_000:
        return "10,000 to 100,000 followers"
    return "over 100,000 followers"


def to_sprout_post_score(
    resp: PredictionResponse,
    req: PredictionRequest,
) -> dict[str, Any]:
    """Format a canonical `PredictionResponse` into a drop-in Sprout `PostScore`-compatible dict."""
    v24 = max(1, round(resp.views_24h))
    v48 = max(1, round(resp.views_48h))
    v7d = max(1, round(resp.views_7d))
    base_48 = max(1.0, resp.account_baseline_48h)
    base_24 = max(1, round(base_48 * HORIZON_24H_RATIO))
    anchor_7d = max(1, round(base_48 * HORIZON_7D_RATIO))

    low48 = max(1.0, resp.quantiles_48h.p25)
    high48 = max(float(v48), resp.quantiles_48h.p75)
    low24 = max(1, round(low48 * HORIZON_24H_RATIO))
    high24 = max(v24, round(high48 * HORIZON_24H_RATIO))
    low7d = max(1, round(low48 * HORIZON_7D_RATIO))
    high7d = max(v7d, round(high48 * HORIZON_7D_RATIO))

    factors = [{"id": f.id, "label": f.label, "lift": round(f.lift, 3)} for f in resp.top_factors]
    reasons = [f.label for f in resp.top_factors[:3]]
    if not reasons:
        reasons = [
            "Nothing here stands out either way, so this is what a typical post from you gets"
            if resp.metadata.n_settled_all > 0
            else "Nothing here stands out either way, so this is what a typical post from an account this size gets"
        ]
    if req.draft.is_pinned:
        reasons = [
            "Pinned: pinned posts get views the writing did not earn, so this is not counted when the guesser learns",
            *reasons[:3],
        ]

    return {
        "baseline24h": base_24,
        "views24h": v24,
        "views48h": v48,
        "views7d": v7d,
        "low24h": low24,
        "high24h": high24,
        "low7d": low7d,
        "high7d": high7d,
        "breakoutPct": min(99, max(1, round(resp.breakout_prob * 100.0))),
        "lift": round(resp.content_lift, 2),
        "factors": factors,
        "reasons": reasons,
        "pinned": bool(req.draft.is_pinned),
        "followerTier": _safe_follower_tier(req.account.followers_count),
        "anchor": "history" if resp.metadata.n_settled_all > 0 else "followers",
        "historyPosts": resp.metadata.n_settled_all,
        "anchorViews7d": anchor_7d,
    }
