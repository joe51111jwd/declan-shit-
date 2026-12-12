"""Exact bit-for-bit Node-v22-verified Python port of `sprout-post-predictor-only.ts`.

Preserves every original TypeScript nuance (UTF-16 string length, JS `Math.round`,
regex word boundaries, and tie/NaN behaviors) for reproducible apples-to-apples
benchmarking against the legacy Sprout predictor.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

BASELINE_ANCHORS_7D: tuple[tuple[int, int], ...] = (
    (0, 6),
    (10, 14),
    (30, 25),
    (100, 45),
    (300, 110),
    (1_000, 150),
    (3_000, 300),
    (10_000, 900),
    (30_000, 1_500),
    (100_000, 4_500),
    (1_000_000, 20_000),
)

WEEK_OVER_DAY: float = 1.5
HISTORY_BIAS: float = 0.9
CONSERVATIVE_BIAS: float = 0.85
FALLBACK_BIAS: float = 0.85
LIFT_FLOOR: float = 0.6
LIFT_CEILING: float = 1.8
MIN_HISTORY_POSTS: int = 5
HISTORY_WINDOW: int = 30
INTERP_48H_OVER_24H: float = WEEK_OVER_DAY ** (math.log(2.0) / math.log(7.0))

_JS_TRIM_RE = re.compile(r"^[\s\ufeff]+|[\s\ufeff]+$")
URL_PATTERN = re.compile(r"https?://[^\s\ufeff]+|\bwww\.[^\s\ufeff]+", re.IGNORECASE | re.ASCII)
GROK = re.compile(r"(^|[\s\ufeff])@grok\b", re.IGNORECASE | re.ASCII)
CONNECT = re.compile(
    r"\b(let'?s connect|drop (?:a )?(?:follow|your)|follow (?:me|for)|dm me|link in bio)\b",
    re.IGNORECASE | re.ASCII,
)


def js_round(x: float) -> int:
    """Exact JavaScript `Math.round` semantics (half toward +Infinity)."""
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value passed to js_round: {x}")
    f = math.floor(x)
    return int(f + 1) if (x - f) >= 0.5 else int(f)


def utf16_len(s: str) -> int:
    """Exact JavaScript `string.length` (UTF-16 code units)."""
    return len(s.encode("utf-16-le")) // 2


def _js_trim(s: str) -> str:
    return _JS_TRIM_RE.sub("", s)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def baseline_views_7d(followers: float | int | None) -> float:
    count = max(0.0, float(followers)) if _is_finite_number(followers) else 0.0
    last_x, last_y = BASELINE_ANCHORS_7D[-1]
    if count >= last_x:
        return float(last_y)
    for idx in range(1, len(BASELINE_ANCHORS_7D)):
        x1, y1 = BASELINE_ANCHORS_7D[idx]
        x0, y0 = BASELINE_ANCHORS_7D[idx - 1]
        if count <= x1:
            t = (count - x0) / (x1 - x0)
            return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))
    return float(last_y)


def baseline_views_24h(followers: float | int | None) -> float:
    return baseline_views_7d(followers) / WEEK_OVER_DAY


def follower_tier(followers: float | int | None) -> str:
    """Exact JS `followerTier` port (including NaN fall-through parity)."""
    if followers is None:
        count = 0.0
    else:
        f = float(followers)
        count = float("nan") if math.isnan(f) else max(0.0, f)
    if count < 100:
        return "under 100 followers"
    if count < 1_000:
        return "100 to 1,000 followers"
    if count < 10_000:
        return "1,000 to 10,000 followers"
    if count < 100_000:
        return "10,000 to 100,000 followers"
    return "over 100,000 followers"


def usable(past_views: Iterable[Any] | None) -> list[float]:
    if past_views is None:
        return []
    return [float(v) for v in past_views if _is_finite_number(v) and v > 0]


def past_views_from_posts(posts: Sequence[dict[str, Any]]) -> list[float]:
    """Extract positive view counts ordered oldest-first by `createdAt`."""
    items: list[tuple[float, float | None, int]] = []
    for idx, post in enumerate(posts):
        views = post.get("viewCount", post.get("view_count"))
        if not _is_finite_number(views) or float(views) <= 0:
            continue
        raw_t = post.get("createdAt", post.get("created_at"))
        ts: float | None = None
        if isinstance(raw_t, str) and raw_t:
            try:
                ts = datetime.fromisoformat(raw_t.replace("Z", "+00:00")).timestamp() * 1000.0
            except ValueError:
                ts = None
        items.append((float(views), ts, idx))
    items.sort(key=lambda it: (it[1] is None, it[1] if it[1] is not None else 0.0, it[2]))
    return [it[0] for it in items]


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if (n % 2 == 1) else (s[mid - 1] + s[mid]) / 2.0


def _quantile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    position = (len(s) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return s[low] + (s[high] - s[low]) * (position - low)


def _sprout_round(value: float) -> int:
    if value >= 1_000:
        return js_round(value / 50.0) * 50
    if value >= 100:
        return js_round(value / 5.0) * 5
    return max(1, js_round(value))


def factors_for(
    text: str,
    followers: float | int | None = None,
    *,
    has_media: bool | None = None,
    media_kind: str | None = None,
    photo_count: int | None = None,
    past_views: Iterable[Any] | None = None,
    local_hour: int | None = None,
    pinned: bool | None = None,
    trend_match: bool | None = None,
) -> list[dict[str, Any]]:
    _ = (followers, has_media, local_hour, pinned)
    trimmed = _js_trim(text or "")
    out: list[dict[str, Any]] = []

    def add(fid: str, label: str, lift: float) -> None:
        out.append({"id": fid, "label": label, "lift": lift})

    chars = utf16_len(_js_trim(URL_PATTERN.sub("", trimmed)))

    if media_kind == "video":
        add("video", "Video holds people for longer, and X rewards posts people stay with", 1.25)
    elif media_kind == "photo" and (1 if photo_count is None else photo_count) >= 2:
        add("photos", "Several pictures give people more to look at", 1.08)
    elif media_kind == "gif":
        add("gif", "GIFs have tended to get a little less than other posts", 0.95)

    if "?" in trimmed:
        add("question", "A question gives people a reason to reply", 1.05)

    if chars < 40:
        add("length", "Very short posts give people little to stay on", 0.9)
    elif chars >= 280:
        add("length", "A longer post people read all the way through tends to get shown to more people", 1.15)
    elif chars >= 140:
        add("length", "A post people read to the end tends to get shown to more people", 1.15)

    past = usable(past_views)
    if len(past) >= MIN_HISTORY_POSTS:
        logs = [math.log(1.0 + v) for v in past]
        recent = logs[-3:]
        earlier = logs[:-3]
        diff = (sum(recent) / len(recent)) - _median(earlier)
        if diff > 0.2:
            add("momentum", "Your last few posts beat your usual, so you are on a roll", 1.1)
        elif diff < -0.2:
            add("momentum", "Your last few posts came in under your usual", 0.85)

    if GROK.search(trimmed):
        add("grok", "Tagging @grok can pull in a reply and some extra reach", 1.2)
    if CONNECT.search(trimmed):
        add("ask", "Asking for follows or connections reads as an ask, and gets less spread", 0.75)
    if trend_match:
        add("trend", "Matches something people are searching for right now", 1.25)
    return out


def score_post(score_input: dict[str, Any]) -> dict[str, Any]:
    """Exact Python port of TS `scorePost(input: ScoreInput): PostScore`."""
    text = score_input.get("text", "")
    followers = score_input.get("followers")
    media_kind = score_input.get("mediaKind", score_input.get("media_kind"))
    photo_count = score_input.get("photoCount", score_input.get("photo_count"))
    past_views_raw = score_input.get("pastViews", score_input.get("past_views"))
    pinned = score_input.get("pinned", False)
    trend_match = score_input.get("trendMatch", score_input.get("trend_match", False))

    past = usable(past_views_raw)
    use_history = len(past) >= MIN_HISTORY_POSTS
    window = past[-HISTORY_WINDOW:] if use_history else []
    anchor_7d = _median(window) if use_history else baseline_views_7d(followers)
    baseline_24h = anchor_7d / WEEK_OVER_DAY

    factors = factors_for(
        text=text,
        followers=followers,
        media_kind=media_kind,
        photo_count=photo_count,
        past_views=past_views_raw,
        pinned=pinned,
        trend_match=trend_match,
    )
    product = 1.0
    for f in factors:
        product *= f["lift"]

    lift = min(LIFT_CEILING, max(LIFT_FLOOR, product)) * (HISTORY_BIAS if use_history else FALLBACK_BIAS)
    views_7d = max(1.0, anchor_7d * lift)
    views_24h = max(1.0, views_7d / WEEK_OVER_DAY)

    low_ratio = 0.55 if use_history else 0.5
    high_ratio = 1.9 if use_history else 2.0
    if len(window) >= 8:
        mid = _median(window)
        low_ratio = min(0.7, max(0.3, _quantile(window, 0.2) / mid))
        high_ratio = min(3.5, max(1.5, _quantile(window, 0.8) / mid))

    breakout_pct = min(30, max(1, js_round(2.0 * lift * lift * (1.5 if baseline_24h < 100 else 1.0))))
    sorted_factors = sorted(factors, key=lambda f: -abs(math.log(f["lift"])))
    reasons = [f["label"] for f in sorted_factors[:3]]
    if len(reasons) == 0:
        reasons.append(
            "Nothing here stands out either way, so this is what a typical post from you gets"
            if use_history
            else "Nothing here stands out either way, so this is what a typical post from an account this size gets"
        )
    if pinned:
        reasons.insert(
            0,
            "Pinned: pinned posts get views the writing did not earn, so this is not counted when the guesser learns",
        )

    out_views_24h = _sprout_round(views_24h)
    out_views_7d = _sprout_round(views_7d)
    return {
        "baseline24h": _sprout_round(baseline_24h),
        "views24h": out_views_24h,
        "views7d": out_views_7d,
        "views48h_interp": out_views_24h * INTERP_48H_OVER_24H,
        "low24h": _sprout_round(views_24h * low_ratio),
        "high24h": _sprout_round(views_24h * high_ratio),
        "low7d": _sprout_round(views_7d * low_ratio),
        "high7d": _sprout_round(views_7d * high_ratio),
        "breakoutPct": breakout_pct,
        "lift": js_round(lift * 100.0) / 100.0,
        "factors": factors,
        "reasons": reasons[:3],
        "pinned": bool(pinned),
        "followerTier": follower_tier(followers),
        "anchor": "history" if use_history else "followers",
        "historyPosts": len(window),
        "anchorViews7d": _sprout_round(anchor_7d),
    }


def _compact(value: float) -> str:
    if value >= 10_000:
        return f"{js_round(value / 1_000.0)}k"
    if value >= 1_000:
        s = f"{value / 1_000.0:.1f}"
        return f"{s[:-2] if s.endswith('.0') else s}k"
    return str(int(value) if float(value).is_integer() else value)


def format_score_line(score: dict[str, Any]) -> str:
    return (
        f"About {_compact(score['low24h'])} to {_compact(score['high24h'])} views in 24 hours, "
        f"{_compact(score['low7d'])} to {_compact(score['high7d'])} in 7 days · "
        f"{score['breakoutPct']}% chance it takes off"
    )


def format_score_basis(score: dict[str, Any]) -> str:
    if score["anchor"] == "history":
        start = f"Starting point: your last {score['historyPosts']} posts usually get about {_compact(score['anchorViews7d'])} views."
    else:
        start = f"Starting point: {score['followerTier']} usually gets about {_compact(score['baseline24h'])} views a day."
    return f"{'. '.join(score['reasons'])}. {start}"


def relative_error(guess: float, actual: float | int | None) -> float | None:
    if actual is None or not _is_finite_number(actual):
        return None
    return abs(float(guess) - float(actual)) / max(float(actual), 10.0)
