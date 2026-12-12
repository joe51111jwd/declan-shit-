/**
 * Sprout Post View Predictor v2 (Zero-Dependency TypeScript, Node v22 native).
 *
 * Ports our Wave 1-4 mathematical and empirical breakthroughs directly into
 * zero-dependency TypeScript while keeping full drop-in compatibility with
 * legacy `sprout-post-predictor-only.ts` callers AND providing an optional
 * remote client (`scorePostRemote`) for the Python FastAPI super-ensemble.
 *
 * Key upgrades over legacy v1:
 *  - Fixes all 9 audited code bugs (hasMedia fallback, URL-stripped `?`,
 *    transitive sort in pastViewsFromPosts, sliced momentum window, distinct
 *    140-279 vs >=280 length lift, NaN-safe followerTier, log-log power-law
 *    baseline calibrated to random X medians, pinned reason preservation,
 *    and finite non-negative validation in relativeError).
 *  - Native `views_48h` horizon calibrated to X's 8h-half-life saturation curve
 *    (24h = 0.89 * 48h, 7d = 1.04 * 48h).
 *  - Strict 48-hour settlement gap (ignores views/metrics of posts <48h old
 *    while still counting their timestamps for 48h Author Diversity cadence).
 *  - Exponentially time-decayed 1/max(y, 10) weighted median (HL = 14 days)
 *    with smooth follower-prior-guarded Empirical Bayes shrinkage (no N=5 cliff).
 *  - Asymmetric left/right semivariance (sigma_L vs sigma_R) decoded over the
 *    21-quantile grid via exact 1/max(Y, 10) weighted median.
 *  - Real-X flop cliffs: self-thread continuation, leading `@` vs `.@`,
 *    5-minute bursts, language mismatch, PROMOTES_* bait regexes, and
 *    post_type + isBlue x parentFollowers + Snowflake reply-speed conditioning.
 */

export type MediaKind = "photo" | "video" | "gif" | "poll" | null;
export type PostType =
  | "original"
  | "reply"
  | "quote"
  | "thread_root"
  | "thread_continuation";
export type VerifiedType = "none" | "blue" | "business" | "government";

export type ScoreInput = {
  text: string;
  followers: number | null | undefined;
  hasMedia?: boolean;
  /** Kind of attachment. Wins over hasMedia when given. */
  mediaKind?: MediaKind;
  photoCount?: number;
  /** Views of the account's own earlier settled posts, oldest first. Non-finite or < 0 entries are ignored. */
  pastViews?: number[];
  /** Accepted for backward compatibility. */
  localHour?: number | null;
  /** Pinned posts get views for reasons beyond the writing. Preserved in reasons without dropping factor reasons. */
  pinned?: boolean;
  /** True when the text matches something trending right now. */
  trendMatch?: boolean;
  /** Optional v2 fields accepted seamlessly on ScoreInput. */
  postType?: PostType;
  threadPosition?: number | null;
  lang?: string | null;
  authorPrimaryLang?: string | null;
  isBlue?: boolean | null;
};

export type ScoreFactor = { id: string; label: string; lift: number };

export type PostScore = {
  baseline24h: number;
  baseline48h: number;
  views24h: number;
  views48h: number;
  views48hMedian: number;
  views7d: number;
  low24h: number;
  high24h: number;
  low48h: number;
  high48h: number;
  low7d: number;
  high7d: number;
  breakoutPct: number;
  flopRiskPct: number;
  lift: number;
  factors: ScoreFactor[];
  reasons: string[];
  pinned: boolean;
  followerTier: string;
  anchor: "history" | "followers";
  historyPosts: number;
  anchorViews48h: number;
  anchorViews7d: number;
};

export type MediaAttachment = {
  kind: "photo" | "video" | "gif" | "poll";
  duration_sec?: number | null;
  width?: number | null;
  height?: number | null;
  alt_text?: string | null;
  media_url?: string | null;
};

export type TargetPostContext = {
  post_id?: string | null;
  url?: string | null;
  author_handle?: string | null;
  author_followers?: number | null;
  author_verified_type?: VerifiedType | null;
  created_at_utc?: string | null;
  text?: string | null;
  current_views?: number | null;
  current_likes?: number | null;
  current_replies?: number | null;
  current_reposts?: number | null;
};

export type DraftPost = {
  text: string;
  post_type?: PostType;
  scheduled_at_utc?: string | null;
  media?: MediaAttachment[];
  has_external_link?: boolean | null;
  is_thread?: boolean;
  thread_length?: number | null;
  thread_position?: number | null;
  is_community_post?: boolean;
  community_member_count?: number | null;
  is_pinned?: boolean;
  lang?: string | null;
  post_id?: string | null;
  conversation_id?: string | null;
  reply_target?: TargetPostContext | null;
  quote_target?: TargetPostContext | null;
};

export type AccountProfile = {
  account_id?: string;
  handle?: string;
  followers_count: number | null | undefined;
  following_count?: number | null;
  statuses_count?: number | null;
  listed_count?: number | null;
  media_count?: number | null;
  likes_given_count?: number | null;
  created_at_utc?: string | null;
  verified_type?: VerifiedType | null;
  is_blue?: boolean | null;
  bio?: string | null;
  primary_lang?: string | null;
};

export type HistoricalPost = {
  post_id?: string;
  created_at_utc?: string | null;
  text?: string;
  post_type?: PostType;
  is_repost_of_other?: boolean;
  media_kind?: "none" | "photo" | "video" | "gif" | "poll";
  media_count?: number;
  has_external_link?: boolean;
  is_pinned?: boolean;
  lang?: string | null;
  is_settled_48h?: boolean;
  views?: number | null;
  views_horizon_hours?: number | null;
  likes?: number | null;
  reposts?: number | null;
  replies?: number | null;
  quotes?: number | null;
  bookmarks?: number | null;
};

export type LiveContext = {
  trending_topics?: string[];
  trend_match_score?: number | null;
};

export type PredictionRequest = {
  draft: DraftPost;
  account: AccountProfile;
  history?: HistoricalPost[];
  context?: LiveContext | null;
};

export type PredictionResponse = {
  views_48h: number;
  views_48h_median: number;
  views_24h: number;
  views_7d: number;
  quantiles_48h: {
    p10: number;
    p25: number;
    p50: number;
    p75: number;
    p90: number;
  };
  uncertainty_sigma_left: number;
  uncertainty_sigma_right: number;
  breakout_prob: number;
  flop_risk_prob: number;
  account_baseline_48h: number;
  content_lift: number;
  top_factors: ScoreFactor[];
  metadata: {
    model_version: string;
    source: "local_ts_v2" | "remote_python_api";
    latency_ms: number;
    est_cost_usd: number;
    settled_history_n: number;
    unsettled_history_n: number;
    anchor_mode: "empirical_bayes" | "followers_prior";
    fallback_reason?: string;
  };
};

export type RemoteScoreOptions = {
  apiUrl?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
};

/** X 8.0-hour half-life saturation curve ratios relative to native 48h horizon. */
export const VIEWS_24H_OVER_48H = 0.89;
export const VIEWS_7D_OVER_48H = 1.04;
/** Kept for drop-in constant exports (derived from 1.04 / 0.89). */
export const WEEK_OVER_DAY = VIEWS_7D_OVER_48H / VIEWS_24H_OVER_48H;
export const HISTORY_BIAS = 0.9;
export const CONSERVATIVE_BIAS = 0.85;
export const FALLBACK_BIAS = 0.85;
export const LIFT_FLOOR = 0.04;
export const LIFT_CEILING = 3.0;
export const MIN_HISTORY_POSTS = 5;
export const HISTORY_WINDOW = 30;
export const SETTLEMENT_GAP_MS = 48 * 3600 * 1000;
export const DECAY_HALF_LIFE_DAYS = 14;
export const TWITTER_SNOWFLAKE_EPOCH_MS = 1288834974657n;

/**
 * Real random X median 48h views by follower count, calibrated to
 * `friends_as_sensors` random <20k accounts (3,948+ accounts) with
 * smooth power-law extension above 20k.
 */
const BASELINE_ANCHORS_48H: Array<[followers: number, views48h: number]> = [
  [0, 12],
  [10, 16],
  [100, 27],
  [300, 35],
  [1_000, 75],
  [3_000, 140],
  [10_000, 350],
  [20_000, 720],
  [50_000, 1_450],
  [100_000, 2_500],
  [1_000_000, 12_000],
];

/** Canonical 21-point quantile grid matching the Python distributional engine. */
export const TAU_21: readonly number[] = [
  0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.65,
  0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99,
];

/** Exact midpoint probability weights summing to 1.0 over TAU_21. */
export const P_21: readonly number[] = TAU_21.map((tau, idx) => {
  const left = idx === 0 ? 0 : (TAU_21[idx - 1] + tau) / 2;
  const right = idx === TAU_21.length - 1 ? 1 : (tau + TAU_21[idx + 1]) / 2;
  return right - left;
});

/** Precomputed standard normal quantiles z(tau) for TAU_21. */
const Z_21: readonly number[] = [
  -2.32634787, -1.95996398, -1.64485363, -1.28155157, -1.03643339, -0.84162123,
  -0.67448975, -0.52440051, -0.38532047, -0.2533471, 0.0, 0.2533471, 0.38532047,
  0.52440051, 0.67448975, 0.84162123, 1.03643339, 1.28155157, 1.64485363,
  1.95996398, 2.32634787,
];

const PRIOR_Z5: readonly number[] = [-1.28155, -0.67449, 0.0, 0.67449, 1.28155];

const URL_PATTERN = /https?:\/\/\S+|\bwww\.\S+/gi;
const GROK_PATTERN = /(^|\s)@grok\b/i;
const PROMOTES_REPLIES_PATTERN =
  /\b(comment below|reply with|drop your|thoughts\?\s*[👇⬇️]?|agree or disagree|rate 1-10|tell me in the replies)\b/i;
const PROMOTES_SHARES_PATTERN =
  /\b(retweet if|repost this|share with|bookmark this|save this for later|tag a friend|rt if)\b/i;
const PROMOTES_CLICKS_PATTERN =
  /\b(click the link|link in bio|full story here|read more\s*[👇⬇️]?|dm me)\b/i;
const FOLLOW_BAIT_PATTERN =
  /\b(let'?s connect|drop (?:a )?(?:follow|your)|follow (?:me|for)|f4f)\b/i;
const NON_PROSE_LANGS = new Set(["zxx", "qme", "und", "qam", "qht", "art"]);

/** Power-law log-log interpolation for baseline 48h views by follower count. */
export function baselineViews48h(followers: number | null | undefined): number {
  const count = Math.max(
    0,
    typeof followers === "number" && Number.isFinite(followers) ? followers : 0
  );
  const last = BASELINE_ANCHORS_48H[BASELINE_ANCHORS_48H.length - 1];
  if (count >= last[0]) {
    const prev = BASELINE_ANCHORS_48H[BASELINE_ANCHORS_48H.length - 2];
    const slope =
      (Math.log(last[1]) - Math.log(prev[1])) /
      (Math.log1p(last[0]) - Math.log1p(prev[0]));
    return Math.exp(
      Math.log(last[1]) + slope * (Math.log1p(count) - Math.log1p(last[0]))
    );
  }
  for (let index = 1; index < BASELINE_ANCHORS_48H.length; index += 1) {
    const [x1, y1] = BASELINE_ANCHORS_48H[index];
    const [x0, y0] = BASELINE_ANCHORS_48H[index - 1];
    if (count <= x1) {
      const t =
        (Math.log1p(count) - Math.log1p(x0)) /
        (Math.log1p(x1) - Math.log1p(x0));
      return Math.exp(Math.log(y0) + t * (Math.log(y1) - Math.log(y0)));
    }
  }
  return last[1];
}

/** Calibrated 7-day baseline views using log-log power-law interpolation. */
export function baselineViews7d(followers: number | null | undefined): number {
  return baselineViews48h(followers) * VIEWS_7D_OVER_48H;
}

/** Calibrated 24-hour baseline views using X's 8h-half-life curve. */
export function baselineViews24h(followers: number | null | undefined): number {
  return baselineViews48h(followers) * VIEWS_24H_OVER_48H;
}

/** Human-readable follower tier with finite guard (fixes NaN misclassification). */
export function followerTier(followers: number | null | undefined): string {
  const count = Math.max(
    0,
    typeof followers === "number" && Number.isFinite(followers) ? followers : 0
  );
  if (count < 100) return "under 100 followers";
  if (count < 1_000) return "100 to 1,000 followers";
  if (count < 10_000) return "1,000 to 10,000 followers";
  if (count < 100_000) return "10,000 to 100,000 followers";
  return "over 100,000 followers";
}

function parseTimestampMs(iso: string | null | undefined): number | null {
  if (!iso || typeof iso !== "string") return null;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

/** Decode millisecond UTC timestamp from a Twitter/X 64-bit Snowflake ID. */
export function decodeSnowflakeMs(idStr: string | null | undefined): number | null {
  if (!idStr || !/^\d{10,22}$/.test(idStr.trim())) return null;
  try {
    const id = BigInt(idStr.trim());
    const msBig = (id >> 22n) + TWITTER_SNOWFLAKE_EPOCH_MS;
    const ms = Number(msBig);
    return Number.isFinite(ms) && ms > 1288834974657 ? ms : null;
  } catch {
    return null;
  }
}

/**
 * Views of stored posts, oldest first.
 * Uses a strictly transitive total-order comparator so null/invalid timestamps
 * never break TimSort ordering, and preserves zero-view posts (no survivorship bias).
 */
export function pastViewsFromPosts(
  posts: Array<{ viewCount?: number | null; createdAt?: string | null }>
): number[] {
  const items: Array<{ views: number; hasTime: boolean; time: number; index: number }> = [];
  for (let index = 0; index < posts.length; index += 1) {
    const post = posts[index];
    const views = post?.viewCount;
    if (typeof views !== "number" || !Number.isFinite(views) || views < 0) {
      continue;
    }
    const parsed = parseTimestampMs(post.createdAt);
    items.push({
      views,
      hasTime: parsed !== null,
      time: parsed ?? 0,
      index,
    });
  }
  items.sort((a, b) => {
    if (a.hasTime !== b.hasTime) return a.hasTime ? -1 : 1;
    if (a.hasTime && a.time !== b.time) return a.time - b.time;
    return a.index - b.index;
  });
  return items.map((item) => item.views);
}

function usableViews(pastViews: number[] | undefined): number[] {
  return (pastViews ?? []).filter(
    (value) => typeof value === "number" && Number.isFinite(value) && value >= 0
  );
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Exact weighted median minimizing sum_j w_j |c - y_j|. */
export function weightedMedian(values: number[], weights: number[]): number {
  if (values.length === 0 || values.length !== weights.length) return 0;
  const pairs: Array<[number, number]> = [];
  let totalWeight = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    const w = weights[i];
    if (Number.isFinite(v) && Number.isFinite(w) && w > 0) {
      pairs.push([v, w]);
      totalWeight += w;
    }
  }
  if (pairs.length === 0 || totalWeight <= 0) return 0;
  pairs.sort((a, b) => a[0] - b[0]);
  const half = totalWeight / 2;
  let cumulative = 0;
  for (let i = 0; i < pairs.length; i += 1) {
    cumulative += pairs[i][1];
    if (cumulative > half) return pairs[i][0];
    if (Math.abs(cumulative - half) <= 1e-12) {
      return i + 1 < pairs.length
        ? (pairs[i][0] + pairs[i + 1][0]) / 2
        : pairs[i][0];
    }
  }
  return pairs[pairs.length - 1][0];
}

/** Exact Bayes-optimal point minimizer for Sprout relativeError |c - y| / max(y, 10). */
export function weightedMedianSprout(
  values: number[],
  probWeights?: number[]
): number {
  const weights = values.map((v, idx) => {
    const base = probWeights ? probWeights[idx] : 1;
    return base / Math.max(v, 10);
  });
  return weightedMedian(values, weights);
}

function weightedQuantile(values: number[], weights: number[], q: number): number {
  if (values.length === 0) return 0;
  const pairs: Array<[number, number]> = [];
  let total = 0;
  for (let i = 0; i < values.length; i += 1) {
    if (Number.isFinite(values[i]) && Number.isFinite(weights[i]) && weights[i] > 0) {
      pairs.push([values[i], weights[i]]);
      total += weights[i];
    }
  }
  if (pairs.length === 0 || total <= 0) return 0;
  pairs.sort((a, b) => a[0] - b[0]);
  const target = Math.min(1, Math.max(0, q)) * total;
  let cum = 0;
  for (let i = 0; i < pairs.length; i += 1) {
    cum += pairs[i][1];
    if (cum >= target) return pairs[i][0];
  }
  return pairs[pairs.length - 1][0];
}

function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

function roundClean(value: number, decimals = 2): number {
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}

function postTypePriorRatio(postType: PostType): number {
  switch (postType) {
    case "thread_continuation":
      return 0.14;
    case "reply":
      return 0.45;
    case "quote":
      return 0.95;
    case "thread_root":
      return 1.05;
    case "original":
    default:
      return 1.0;
  }
}

function inferThreadPositionLift(pos: number): number {
  if (pos <= 1) return 1.0;
  if (pos === 2) return 0.15;
  if (pos === 3) return 0.1;
  if (pos === 4) return 0.07;
  return 0.05;
}

function inferReplySpeedLift(ageSec: number): number {
  if (ageSec < 5 * 60) return 1.38;
  if (ageSec < 30 * 60) return 1.17;
  if (ageSec < 60 * 60) return 1.03;
  if (ageSec < 6 * 3600) return 0.97;
  if (ageSec < 24 * 3600) return 0.81;
  return 0.76;
}

function inferReplyParentBlueLift(
  isBlue: boolean,
  parentFollowers: number | null | undefined
): number {
  if (parentFollowers == null || !Number.isFinite(parentFollowers) || parentFollowers < 0) {
    return isBlue ? 1.12 : 1.0;
  }
  if (parentFollowers < 1_000) return isBlue ? 0.92 : 0.82;
  if (parentFollowers < 10_000) return isBlue ? 1.05 : 0.88;
  if (parentFollowers < 100_000) return isBlue ? 1.35 : 0.96;
  if (parentFollowers < 1_000_000) return isBlue ? 1.65 : 1.04;
  return isBlue ? 1.55 : 0.82;
}

function resolveEffectiveMedia(input: {
  mediaKind?: MediaKind;
  hasMedia?: boolean;
  photoCount?: number;
  media?: MediaAttachment[];
}): {
  kind: MediaKind;
  photoCount: number;
  videoDurationSec: number | null;
  hasAnyMedia: boolean;
} {
  if (input.media && input.media.length > 0) {
    const videos = input.media.filter((m) => m.kind === "video");
    const photos = input.media.filter((m) => m.kind === "photo");
    const gifs = input.media.filter((m) => m.kind === "gif");
    const polls = input.media.filter((m) => m.kind === "poll");
    if (videos.length > 0 && photos.length === 0 && gifs.length === 0) {
      const maxDur = videos.reduce<number | null>((acc, v) => {
        if (typeof v.duration_sec === "number" && Number.isFinite(v.duration_sec)) {
          return acc === null ? v.duration_sec : Math.max(acc, v.duration_sec);
        }
        return acc;
      }, null);
      return { kind: "video", photoCount: 0, videoDurationSec: maxDur, hasAnyMedia: true };
    }
    if (videos.length > 0) {
      return { kind: "video", photoCount: photos.length, videoDurationSec: null, hasAnyMedia: true };
    }
    if (photos.length > 0) {
      return { kind: "photo", photoCount: photos.length, videoDurationSec: null, hasAnyMedia: true };
    }
    if (gifs.length > 0) {
      return { kind: "gif", photoCount: 0, videoDurationSec: null, hasAnyMedia: true };
    }
    if (polls.length > 0) {
      return { kind: "poll", photoCount: 0, videoDurationSec: null, hasAnyMedia: true };
    }
  }
  if (input.mediaKind != null) {
    return {
      kind: input.mediaKind,
      photoCount: input.mediaKind === "photo" ? Math.max(1, input.photoCount ?? 1) : 0,
      videoDurationSec: null,
      hasAnyMedia: true,
    };
  }
  if (input.hasMedia === true) {
    return {
      kind: "photo",
      photoCount: Math.max(1, input.photoCount ?? 1),
      videoDurationSec: null,
      hasAnyMedia: true,
    };
  }
  return { kind: null, photoCount: 0, videoDurationSec: null, hasAnyMedia: false };
}

function inferAuthorPrimaryLang(
  explicitLang: string | null | undefined,
  history: HistoricalPost[]
): string | null {
  if (explicitLang && explicitLang.trim().length > 0) {
    return explicitLang.trim().toLowerCase();
  }
  const counts = new Map<string, number>();
  for (const h of history) {
    const lang = h.lang?.trim().toLowerCase();
    if (!lang || NON_PROSE_LANGS.has(lang)) continue;
    counts.set(lang, (counts.get(lang) ?? 0) + 1);
  }
  let bestLang: string | null = null;
  let bestCount = 0;
  for (const [lang, count] of counts.entries()) {
    if (count > bestCount) {
      bestLang = lang;
      bestCount = count;
    }
  }
  return bestCount >= 3 ? bestLang : null;
}

type InternalFactorEval = {
  factors: ScoreFactor[];
  productLift: number;
  extraFlopProb: number;
};

function evaluateFactors(params: {
  text: string;
  postType: PostType;
  threadPosition: number | null;
  mediaKind: MediaKind;
  photoCount: number;
  videoDurationSec: number | null;
  hasAnyMedia: boolean;
  hasExternalLink: boolean;
  draftLang: string | null;
  authorPrimaryLang: string | null;
  trendMatch: boolean;
  isBlue: boolean;
  replyTarget: TargetPostContext | null;
  replyAgeSec: number | null;
  settledWindowViews: number[];
  dtPrevOrigSec: number | null;
  origCount48h: number;
  isCommunityPost: boolean;
  usingSameTypeAnchor: boolean;
}): InternalFactorEval {
  const rawText = (params.text ?? "").trim();
  const cleanText = rawText.replace(URL_PATTERN, "").trim();
  const chars = cleanText.length;
  const factors: ScoreFactor[] = [];
  let extraFlopProb = 0;

  const add = (id: string, label: string, lift: number) => {
    factors.push({ id, label, lift });
  };

  // 1. Post-type & self-thread continuation cliffs
  const threadPos =
    params.threadPosition != null && Number.isFinite(params.threadPosition)
      ? Math.max(1, Math.round(params.threadPosition))
      : params.postType === "thread_continuation"
        ? 2
        : 1;

  if (params.postType === "thread_continuation" || threadPos >= 2) {
    const cliff = inferThreadPositionLift(Math.max(2, threadPos));
    add(
      "self_thread_cliff",
      "Self-thread continuations drop sharply in feed reach compared to the opening post",
      cliff
    );
    extraFlopProb += 0.08;
  } else if (params.postType === "reply") {
    if (!params.usingSameTypeAnchor) {
      add("reply_regime", "Replies do not enter main out-of-network For You feeds", 0.45);
    }
    if (params.replyAgeSec != null && Number.isFinite(params.replyAgeSec) && params.replyAgeSec >= 0) {
      const speedLift = inferReplySpeedLift(params.replyAgeSec);
      if (Math.abs(speedLift - 1.0) >= 0.03) {
        add(
          "reply_speed",
          speedLift > 1
            ? "Early reply within minutes of the parent post catches peak conversation traffic"
            : "Late reply on an older thread sits lower in the reply ranking",
          speedLift
        );
      }
    }
    const parentBlueLift = inferReplyParentBlueLift(
      params.isBlue,
      params.replyTarget?.author_followers
    );
    if (Math.abs(parentBlueLift - 1.0) >= 0.04) {
      add(
        "reply_parent_blue",
        parentBlueLift > 1
          ? "Verified reply on an active larger account receives higher detail-page ranking"
          : "Reply faces parent-audience size or congestion limits",
        parentBlueLift
      );
    }
  } else if (params.postType === "quote" && !params.usingSameTypeAnchor) {
    add("quote_regime", "Quote posts carry full feed eligibility plus quoted context", 1.02);
  }

  if (params.isCommunityPost) {
    add("community_post", "Community posts are excluded from main out-of-network discovery", 0.72);
    extraFlopProb += 0.05;
  }

  // 2. Leading @mention flop cliff (vs safe .@mention)
  if (
    (params.postType === "original" || params.postType === "thread_root") &&
    rawText.startsWith("@")
  ) {
    add(
      "leading_mention",
      "Starting an original post with @mention restricts feed distribution (use .@ to avoid this cliff)",
      0.62
    );
    extraFlopProb += 0.08;
  }

  // 3. Media (fixes Bug 1: hasMedia fallback + single-photo 1.04x lift)
  if (params.mediaKind === "video") {
    const immersive = params.videoDurationSec != null && params.videoDurationSec > 10;
    add(
      "video",
      immersive
        ? "Native video over 10 seconds enters X's dedicated video feed"
        : "Video holds viewer dwell time and increases breakout upside",
      immersive ? 1.18 : 1.14
    );
  } else if (params.mediaKind === "photo" && params.photoCount >= 2) {
    add("photos", "Multiple photos shield against flops and boost dwell time", 1.12);
    extraFlopProb -= 0.02;
  } else if (params.mediaKind === "photo") {
    add("photo", "A single photo adds visual stop power in the feed", 1.04);
  } else if (params.mediaKind === "gif") {
    add("gif", "GIF attachments lift engagement slightly on original posts", 1.12);
  } else if (params.mediaKind === "poll") {
    add("poll", "Polls encourage quick taps and replies", 1.06);
  }

  // 4. Question check AFTER URL stripping (fixes Bug 2: ?utm=... bug)
  if (cleanText.includes("?")) {
    add("question", "A genuine question invites replies and protects against low-view flops", 1.05);
    extraFlopProb -= 0.02;
  }

  // 5. Distinct length tiers matching real USC within-account lift (fixes Bug 5)
  if (chars < 40) {
    add("length", "Very short posts have minimal reading dwell and higher flop risk", 0.9);
    extraFlopProb += 0.04;
  } else if (chars >= 280) {
    add("length", "Long-form Note Tweets (>=280 chars) earn high click-dwell depth", 1.18);
    extraFlopProb -= 0.02;
  } else if (chars >= 140) {
    add("length", "Medium-long posts (140-279 chars) earn stronger reading dwell", 1.09);
  }

  // 6. External link without native media
  if (params.hasExternalLink && !params.hasAnyMedia) {
    add("external_link", "Outbound links pull readers off X and dampen breakout reach", 0.94);
    extraFlopProb += 0.03;
  }

  // 7. Cadence / 5-minute burst & 48h Author Diversity fatigue
  if (params.dtPrevOrigSec != null && params.dtPrevOrigSec >= 0 && params.dtPrevOrigSec < 300) {
    add("burst_5m", "Posting within 5 minutes of an earlier post triggers burst cannibalization", 0.88);
    extraFlopProb += 0.05;
  } else if (params.origCount48h >= 8) {
    add("cadence_48h", "High 48-hour posting volume increases Author Diversity self-competition", 0.9);
  } else if (params.origCount48h >= 4) {
    add("cadence_48h", "Several recent posts in the 48-hour window share follower feed slots", 0.94);
  }

  // 8. Language mismatch / non-prose flop cliff
  const draftLang = params.draftLang?.trim().toLowerCase() ?? null;
  if (
    draftLang &&
    (NON_PROSE_LANGS.has(draftLang) ||
      (params.authorPrimaryLang != null && draftLang !== params.authorPrimaryLang))
  ) {
    add(
      "lang_mismatch",
      "Language mismatch or non-prose text reduces reach to existing followers",
      0.82
    );
    extraFlopProb += 0.06;
  }

  // 9. PROMOTES_* engagement-bait head zeroing & follow bait
  const hasBait =
    PROMOTES_REPLIES_PATTERN.test(cleanText) ||
    PROMOTES_SHARES_PATTERN.test(cleanText) ||
    PROMOTES_CLICKS_PATTERN.test(cleanText) ||
    FOLLOW_BAIT_PATTERN.test(cleanText);
  if (hasBait) {
    add(
      "engagement_bait",
      "Engagement-bait phrasing triggers X safety labels that zero out ranking heads",
      0.78
    );
    extraFlopProb += 0.06;
  }

  // 10. Momentum computed strictly on the sliced recent window (fixes Bug 4!)
  const win = params.settledWindowViews;
  if (win.length >= MIN_HISTORY_POSTS) {
    const logs = win.map((v) => Math.log1p(v));
    const recent = logs.slice(-3);
    const earlier = logs.slice(0, -3);
    const diff = median(recent) - median(earlier);
    if (diff > 0.25) {
      add("momentum", "Your recent settled posts are trending above your recent baseline", 1.08);
    } else if (diff < -0.25) {
      add("momentum", "Your recent settled posts came in below your recent baseline", 0.86);
      extraFlopProb += 0.05;
    }
  }

  if (GROK_PATTERN.test(cleanText)) {
    add("grok", "Tagging @grok can draw a reply and secondary impressions", 1.1);
  }
  if (params.trendMatch) {
    add("trend", "Matches a topic people are actively discussing right now", 1.2);
  }

  const rawProduct = factors.reduce((total, factor) => total * factor.lift, 1.0);
  const productLift = clamp(rawProduct, LIFT_FLOOR, LIFT_CEILING);
  return { factors, productLift, extraFlopProb };
}

/** Public legacy-compatible factor helper (now with all bug fixes applied). */
export function factorsFor(input: ScoreInput): ScoreFactor[] {
  const past = usableViews(input.pastViews);
  const window = past.slice(-HISTORY_WINDOW);
  const media = resolveEffectiveMedia({
    mediaKind: input.mediaKind,
    hasMedia: input.hasMedia,
    photoCount: input.photoCount,
  });
  const hasLink = URL_PATTERN.test(input.text ?? "");
  URL_PATTERN.lastIndex = 0;

  return evaluateFactors({
    text: input.text ?? "",
    postType: input.postType ?? "original",
    threadPosition: input.threadPosition ?? null,
    mediaKind: media.kind,
    photoCount: media.photoCount,
    videoDurationSec: media.videoDurationSec,
    hasAnyMedia: media.hasAnyMedia,
    hasExternalLink: hasLink,
    draftLang: input.lang ?? null,
    authorPrimaryLang: input.authorPrimaryLang ?? null,
    trendMatch: Boolean(input.trendMatch),
    isBlue: Boolean(input.isBlue),
    replyTarget: null,
    replyAgeSec: null,
    settledWindowViews: window,
    dtPrevOrigSec: null,
    origCount48h: 0,
    isCommunityPost: false,
    usingSameTypeAnchor: true,
  }).factors;
}

type AnchorEstimate = {
  ebMedian48h: number;
  ebBayes48h: number;
  sigmaL: number;
  sigmaR: number;
  baseFlopProb: number;
  nEff: number;
  settledCount: number;
  unsettledCount: number;
  anchorMode: "empirical_bayes" | "followers_prior";
  usingSameTypeAnchor: boolean;
  settledWindowViews: number[];
  dtPrevOrigSec: number | null;
  origCount48h: number;
};

function estimateAccountAnchor(req: PredictionRequest): AnchorEstimate {
  const postType: PostType = req.draft.post_type ?? "original";
  const hasFollowers =
    typeof req.account.followers_count === "number" &&
    Number.isFinite(req.account.followers_count) &&
    req.account.followers_count >= 0;

  const priorBase48h = hasFollowers
    ? baselineViews48h(req.account.followers_count)
    : 85;
  const sigmaPrior = hasFollowers ? 0.9 : 1.25;
  const k0 = hasFollowers ? 1.0 : 0.6;

  const scheduledMs =
    parseTimestampMs(req.draft.scheduled_at_utc) ??
    decodeSnowflakeMs(req.draft.post_id);

  const history = (req.history ?? []).filter((h) => !h.is_repost_of_other);

  type SettledEntry = {
    views: number;
    ageDays: number;
    timeWeight: number;
    postType: PostType;
    hasExternalLink: boolean;
    hasMedia: boolean;
  };

  const settledAll: SettledEntry[] = [];
  let unsettledCount = 0;
  let dtPrevOrigSec: number | null = null;
  let origCount48h = 0;

  // First pass: strictly enforce causal boundary and 48h settlement gap
  const validPastTimes: Array<{ ms: number | null; post: HistoricalPost; idx: number }> = [];
  for (let i = 0; i < history.length; i += 1) {
    const h = history[i];
    const hMs = parseTimestampMs(h.created_at_utc) ?? decodeSnowflakeMs(h.post_id);
    if (scheduledMs !== null && hMs !== null && hMs >= scheduledMs) {
      continue;
    }
    validPastTimes.push({ ms: hMs, post: h, idx: i });
  }

  validPastTimes.sort((a, b) => {
    const aHas = a.ms !== null;
    const bHas = b.ms !== null;
    if (aHas !== bHas) return aHas ? -1 : 1;
    if (aHas && a.ms !== b.ms) return (a.ms as number) - (b.ms as number);
    return a.idx - b.idx;
  });

  const totalPast = validPastTimes.length;
  for (let rank = 0; rank < totalPast; rank += 1) {
    const { ms: hMs, post: h } = validPastTimes[rank];
    const hType: PostType = h.post_type ?? "original";

    // Cadence stats use ALL strictly prior posts (including unsettled <48h posts!)
    if (scheduledMs !== null && hMs !== null) {
      const dtMs = scheduledMs - hMs;
      if (dtMs > 0) {
        if (hType === "original" || hType === "thread_root") {
          const dtSec = dtMs / 1000;
          if (dtPrevOrigSec === null || dtSec < dtPrevOrigSec) {
            dtPrevOrigSec = dtSec;
          }
          if (dtMs <= SETTLEMENT_GAP_MS) {
            origCount48h += 1;
          }
        }
      }
    }

    // Strict 48-hour settlement gap: NEVER read views of posts <48h old or marked unsettled
    const insideSettlementGap =
      h.is_settled_48h === false ||
      (scheduledMs !== null && hMs !== null && scheduledMs - hMs < SETTLEMENT_GAP_MS);

    if (insideSettlementGap) {
      unsettledCount += 1;
      continue;
    }

    const v = h.views;
    if (typeof v !== "number" || !Number.isFinite(v) || v < 0) {
      continue;
    }

    // Normalize 24h or 7d historical view counts onto the 48h horizon if provided
    let views48 = v;
    if (typeof h.views_horizon_hours === "number" && Number.isFinite(h.views_horizon_hours)) {
      if (h.views_horizon_hours > 0 && h.views_horizon_hours <= 30) {
        views48 = v / VIEWS_24H_OVER_48H;
      } else if (h.views_horizon_hours >= 120) {
        views48 = v / VIEWS_7D_OVER_48H;
      }
    }

    const ageDays =
      scheduledMs !== null && hMs !== null
        ? Math.max(0, (scheduledMs - hMs) / 86_400_000)
        : (totalPast - 1 - rank) * 1.5;

    const timeWeight = Math.pow(0.5, ageDays / DECAY_HALF_LIFE_DAYS);
    const hasMedia =
      h.media_kind != null && h.media_kind !== "none"
        ? true
        : (h.media_count ?? 0) > 0;
    const hasLink =
      h.has_external_link != null
        ? Boolean(h.has_external_link)
        : URL_PATTERN.test(h.text ?? "");
    URL_PATTERN.lastIndex = 0;

    settledAll.push({
      views: views48,
      ageDays,
      timeWeight,
      postType: hType,
      hasExternalLink: hasLink,
      hasMedia,
    });
  }

  // Prefer same post_type when >= 3 settled posts match; otherwise use all settled
  const sameType = settledAll.filter((s) => s.postType === postType);
  const usingSameTypeAnchor = sameType.length >= 3;
  const activePool = (usingSameTypeAnchor ? sameType : settledAll).slice(-60);
  const settledWindowViews = activePool.slice(-HISTORY_WINDOW).map((s) => s.views);

  // Prior aligns with the pool's regime (avoid double-applying postType ratio!)
  const priorMed48h = Math.max(
    1,
    usingSameTypeAnchor ? priorBase48h * postTypePriorRatio(postType) : priorBase48h
  );
  const priorValues = PRIOR_Z5.map((z) => Math.max(0.5, priorMed48h * Math.exp(z * sigmaPrior)));
  const priorWeights = PRIOR_Z5.map(() => 1 / PRIOR_Z5.length);
  const priorBayes48h = Math.max(1, weightedMedianSprout(priorValues, priorWeights));

  const nEff = activePool.reduce((acc, s) => acc + s.timeWeight, 0);

  // Smooth log-space Empirical Bayes shrinkage (zero cliff at N=5, immune to 1/y prior dominance)
  let ebMedian48h = priorMed48h;
  let ebBayes48h = priorBayes48h;

  if (activePool.length > 0 && nEff > 0) {
    const obsVals = activePool.map((s) => s.views);
    const obsTimeW = activePool.map((s) => s.timeWeight);
    const obsTdMed = Math.max(0.5, weightedQuantile(obsVals, obsTimeW, 0.5));
    const obsTdWmed10 = Math.max(0.5, weightedMedianSprout(obsVals, obsTimeW));

    const shrinkObs = nEff / (nEff + k0);
    ebMedian48h = Math.max(
      1,
      Math.exp((1 - shrinkObs) * Math.log(priorMed48h) + shrinkObs * Math.log(obsTdMed))
    );
    ebBayes48h = Math.max(
      1,
      Math.exp((1 - shrinkObs) * Math.log(priorBayes48h) + shrinkObs * Math.log(obsTdWmed10))
    );

    // Format-matched subtle adjustment when bimodal external-link history exists
    const draftHasLink =
      req.draft.has_external_link != null
        ? Boolean(req.draft.has_external_link)
        : URL_PATTERN.test(req.draft.text ?? "");
    URL_PATTERN.lastIndex = 0;

    if (activePool.length >= 6) {
      const sameLinkPool = activePool.filter((s) => s.hasExternalLink === draftHasLink);
      const otherLinkPool = activePool.filter((s) => s.hasExternalLink !== draftHasLink);
      if (sameLinkPool.length >= 3 && otherLinkPool.length >= 3) {
        const sameMed = weightedQuantile(
          sameLinkPool.map((s) => s.views),
          sameLinkPool.map((s) => s.timeWeight),
          0.5
        );
        const linkShrink = sameLinkPool.length / (sameLinkPool.length + 5);
        const logAdj = clamp(Math.log1p(sameMed) - Math.log1p(ebMedian48h), -0.9, 0.9);
        ebMedian48h = Math.max(1, ebMedian48h * Math.exp(linkShrink * logAdj));
      }
    }
  }

  // Asymmetric left/right semivariance calibrated to verified random-X medians (sigma_L=0.748, sigma_R=1.034)
  const priorSigmaL = 0.72;
  const priorSigmaR = 1.0;
  const logCenter = Math.log1p(ebMedian48h);
  let leftSqSum = 0;
  let leftW = 0;
  let rightSqSum = 0;
  let rightW = 0;
  let flopW = 0;

  for (const s of activePool) {
    const diff = Math.log1p(s.views) - logCenter;
    if (diff <= 0) {
      leftSqSum += s.timeWeight * diff * diff;
      leftW += s.timeWeight;
    } else {
      rightSqSum += s.timeWeight * diff * diff;
      rightW += s.timeWeight;
    }
    if (s.views < 0.3 * ebMedian48h) {
      flopW += s.timeWeight;
    }
  }

  const varPriorL = priorSigmaL * priorSigmaL;
  const varPriorR = priorSigmaR * priorSigmaR;
  const sigmaLBase = Math.sqrt((2.0 * varPriorL + leftSqSum) / (2.0 + leftW));
  const sigmaRBase = Math.sqrt((2.0 * varPriorR + rightSqSum) / (2.0 + rightW));

  // Propagate finite-sample estimation uncertainty smoothly into predictive spread
  const varAnchor =
    (sigmaPrior * sigmaPrior * sigmaLBase * sigmaLBase) /
    (sigmaLBase * sigmaLBase + nEff * sigmaPrior * sigmaPrior);

  const sigmaL = clamp(Math.sqrt(sigmaLBase * sigmaLBase + varAnchor), 0.22, 1.35);
  const sigmaR = clamp(Math.sqrt(sigmaRBase * sigmaRBase + varAnchor), 0.28, 1.75);
  const baseFlopProb = clamp((0.06 * 4 + flopW) / (4 + nEff), 0.01, 0.45);

  return {
    ebMedian48h,
    ebBayes48h,
    sigmaL,
    sigmaR,
    baseFlopProb,
    nEff,
    settledCount: settledAll.length,
    unsettledCount,
    anchorMode: settledAll.length > 0 ? "empirical_bayes" : "followers_prior",
    usingSameTypeAnchor,
    settledWindowViews,
    dtPrevOrigSec,
    origCount48h,
  };
}

/**
 * Build the 21-point asymmetric split-LogNormal + flop-mixture distribution
 * and decode ONCE via exact 1/max(Y, 10) weighted median.
 */
function decodeAsymmetricDistribution(params: {
  median48h: number;
  sigmaL: number;
  sigmaR: number;
  flopProb: number;
}): {
  views48hBayes: number;
  quantiles: { p10: number; p25: number; p50: number; p75: number; p90: number };
  breakoutProb: number;
} {
  const mu = Math.log(Math.max(1, params.median48h));
  const pFlop = clamp(params.flopProb, 0.0, 0.55);
  const flopDrop = 1.35; // ~0.26x residual flop shift in log space

  const atoms: number[] = [];
  const weights: number[] = [];

  for (let i = 0; i < TAU_21.length; i += 1) {
    const z = Z_21[i];
    const spread = z < 0 ? params.sigmaL : params.sigmaR;
    const bulkVal = Math.max(0.5, Math.exp(mu + z * spread));
    atoms.push(bulkVal);
    weights.push((1 - pFlop) * P_21[i]);

    if (pFlop > 0.005) {
      const flopVal = Math.max(0.5, Math.exp(mu - flopDrop + z * 0.4));
      atoms.push(flopVal);
      weights.push(pFlop * P_21[i]);
    }
  }

  const views48hBayes = Math.max(1, weightedMedianSprout(atoms, weights));
  const p10 = Math.max(1, weightedQuantile(atoms, weights, 0.1));
  const p25 = Math.max(1, weightedQuantile(atoms, weights, 0.25));
  const p50 = Math.max(1, weightedQuantile(atoms, weights, 0.5));
  const p75 = Math.max(1, weightedQuantile(atoms, weights, 0.75));
  const p90 = Math.max(1, weightedQuantile(atoms, weights, 0.9));

  // Probability of >3x breakout above the conditional median anchor
  let breakoutMass = 0;
  const breakoutThreshold = Math.max(30, params.median48h * 3.0);
  for (let i = 0; i < atoms.length; i += 1) {
    if (atoms[i] >= breakoutThreshold) breakoutMass += weights[i];
  }

  return {
    views48hBayes,
    quantiles: { p10, p25, p50, p75, p90 },
    breakoutProb: clamp(breakoutMass, 0.01, 0.45),
  };
}

/**
 * Canonical v2 pre-publication predictor (`PredictionRequest -> PredictionResponse`).
 * Zero external dependencies, strict 48h settlement gap, exact 1/max(Y,10) Bayes decoding.
 */
export function scorePostV2(req: PredictionRequest): PredictionResponse {
  const t0 = performance.now();
  const draft = req.draft;
  const account = req.account;
  const history = req.history ?? [];

  const anchor = estimateAccountAnchor(req);
  const media = resolveEffectiveMedia({ media: draft.media });

  const hasLink =
    draft.has_external_link != null
      ? Boolean(draft.has_external_link)
      : URL_PATTERN.test(draft.text ?? "");
  URL_PATTERN.lastIndex = 0;

  const isBlue =
    account.is_blue != null
      ? Boolean(account.is_blue)
      : account.verified_type != null && account.verified_type !== "none";

  // Zero-API Snowflake or timestamp reply age
  const draftMs =
    parseTimestampMs(draft.scheduled_at_utc) ?? decodeSnowflakeMs(draft.post_id);
  const parentMs =
    parseTimestampMs(draft.reply_target?.created_at_utc) ??
    decodeSnowflakeMs(draft.reply_target?.post_id) ??
    decodeSnowflakeMs(draft.conversation_id);
  const replyAgeSec =
    draftMs !== null && parentMs !== null && draftMs >= parentMs
      ? (draftMs - parentMs) / 1000
      : null;

  const authorPrimaryLang = inferAuthorPrimaryLang(account.primary_lang, history);
  const trendMatch = (req.context?.trend_match_score ?? 0) >= 0.5;

  const factorEval = evaluateFactors({
    text: draft.text ?? "",
    postType: draft.post_type ?? "original",
    threadPosition: draft.thread_position ?? null,
    mediaKind: media.kind,
    photoCount: media.photoCount,
    videoDurationSec: media.videoDurationSec,
    hasAnyMedia: media.hasAnyMedia,
    hasExternalLink: hasLink,
    draftLang: draft.lang ?? null,
    authorPrimaryLang,
    trendMatch,
    isBlue,
    replyTarget: draft.reply_target ?? null,
    replyAgeSec,
    settledWindowViews: anchor.settledWindowViews,
    dtPrevOrigSec: anchor.dtPrevOrigSec,
    origCount48h: anchor.origCount48h,
    isCommunityPost: Boolean(draft.is_community_post),
    usingSameTypeAnchor: anchor.usingSameTypeAnchor,
  });

  // Blend median-space lift with exact Bayes-weighted anchor to protect regime drops
  const liftedMedian48h = Math.max(1, anchor.ebMedian48h * factorEval.productLift);
  const flopProb = clamp(anchor.baseFlopProb + factorEval.extraFlopProb, 0.01, 0.75);

  const decoded = decodeAsymmetricDistribution({
    median48h: liftedMedian48h,
    sigmaL: anchor.sigmaL,
    sigmaR: anchor.sigmaR,
    flopProb,
  });

  // Guard against regime-drop lag (e.g. @topnewsbycpac): cap using exact time-decayed weighted median * lift
  const regimeGuard48h = Math.max(1, anchor.ebBayes48h * factorEval.productLift);
  const views48h = Math.max(1, roundClean(Math.min(decoded.views48hBayes, regimeGuard48h), 2));
  const views24h = Math.max(1, roundClean(views48h * VIEWS_24H_OVER_48H, 2));
  const views7d = Math.max(1, roundClean(views48h * VIEWS_7D_OVER_48H, 2));

  const sortedFactors = [...factorEval.factors].sort(
    (a, b) => Math.abs(Math.log(b.lift)) - Math.abs(Math.log(a.lift))
  );

  const latencyMs = roundClean(Math.max(0.01, performance.now() - t0), 3);

  return {
    views_48h: views48h,
    views_48h_median: roundClean(decoded.quantiles.p50, 2),
    views_24h: views24h,
    views_7d: views7d,
    quantiles_48h: {
      p10: roundClean(decoded.quantiles.p10, 2),
      p25: roundClean(decoded.quantiles.p25, 2),
      p50: roundClean(decoded.quantiles.p50, 2),
      p75: roundClean(decoded.quantiles.p75, 2),
      p90: roundClean(decoded.quantiles.p90, 2),
    },
    uncertainty_sigma_left: roundClean(anchor.sigmaL, 4),
    uncertainty_sigma_right: roundClean(anchor.sigmaR, 4),
    breakout_prob: roundClean(decoded.breakoutProb, 4),
    flop_risk_prob: roundClean(flopProb, 4),
    account_baseline_48h: roundClean(anchor.ebBayes48h, 2),
    content_lift: roundClean(factorEval.productLift, 4),
    top_factors: sortedFactors,
    metadata: {
      model_version: "sprout-ts-v2.0.0",
      source: "local_ts_v2",
      latency_ms: latencyMs,
      est_cost_usd: 0,
      settled_history_n: anchor.settledCount,
      unsettled_history_n: anchor.unsettledCount,
      anchor_mode: anchor.anchorMode,
    },
  };
}

/**
 * Calls the Python FastAPI super-ensemble `/predict` service and falls back
 * gracefully to local zero-dependency `scorePostV2` on timeout or network error.
 */
export async function scorePostRemote(
  req: PredictionRequest,
  options: RemoteScoreOptions = {}
): Promise<PredictionResponse> {
  const apiUrl = (
    options.apiUrl ??
    (typeof process !== "undefined" ? process.env.PREDICTOR_API_URL : undefined) ??
    "http://127.0.0.1:8000"
  ).replace(/\/$/, "");
  const timeoutMs = options.timeoutMs ?? 2500;
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  const t0 = performance.now();
  try {
    if (typeof fetchFn !== "function") {
      throw new Error("fetch API unavailable in runtime");
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let response: Response;
    try {
      response = await fetchFn(`${apiUrl}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from ${apiUrl}/predict`);
    }
    const payload = (await response.json()) as Partial<PredictionResponse>;
    if (
      typeof payload.views_48h !== "number" ||
      !Number.isFinite(payload.views_48h) ||
      payload.views_48h < 0
    ) {
      throw new Error("Invalid PredictionResponse payload: missing numeric views_48h");
    }
    const latencyMs = roundClean(performance.now() - t0, 3);
    const localFallback = scorePostV2(req);
    return {
      ...localFallback,
      ...payload,
      metadata: {
        ...localFallback.metadata,
        ...(payload.metadata ?? {}),
        source: "remote_python_api",
        latency_ms: latencyMs,
      },
    };
  } catch (err) {
    const fallback = scorePostV2(req);
    const reason = err instanceof Error ? err.message : String(err);
    return {
      ...fallback,
      metadata: {
        ...fallback.metadata,
        source: "local_ts_v2",
        fallback_reason: reason,
      },
    };
  }
}

/**
 * Drop-in replacement for legacy `scorePost(input: ScoreInput): PostScore`.
 * Eliminates the N=5 cliff, coarse 5/50 rounding noise, and all 9 code bugs.
 */
export function scorePost(input: ScoreInput): PostScore {
  const past = usableViews(input.pastViews);
  const media = resolveEffectiveMedia({
    mediaKind: input.mediaKind,
    hasMedia: input.hasMedia,
    photoCount: input.photoCount,
  });

  const mediaAttachments: MediaAttachment[] = [];
  if (media.kind === "photo") {
    for (let i = 0; i < Math.max(1, media.photoCount); i += 1) {
      mediaAttachments.push({ kind: "photo" });
    }
  } else if (media.kind != null) {
    mediaAttachments.push({ kind: media.kind });
  }

  const history: HistoricalPost[] = past.map((views, idx) => ({
    post_id: `legacy_${idx}`,
    post_type: input.postType ?? "original",
    is_settled_48h: true,
    views,
  }));

  const res = scorePostV2({
    draft: {
      text: input.text ?? "",
      post_type: input.postType ?? "original",
      thread_position: input.threadPosition ?? null,
      media: mediaAttachments,
      is_pinned: Boolean(input.pinned),
      lang: input.lang ?? null,
    },
    account: {
      followers_count: input.followers,
      is_blue: input.isBlue ?? null,
      primary_lang: input.authorPrimaryLang ?? null,
    },
    history,
    context: input.trendMatch ? { trend_match_score: 1.0 } : null,
  });

  const windowLen = Math.min(past.length, HISTORY_WINDOW);
  const useHistory = past.length > 0;
  const views48h = Math.max(1, Math.round(res.views_48h));
  const views24h = Math.max(1, Math.round(res.views_24h));
  const views7d = Math.max(1, Math.round(res.views_7d));
  const baseline48h = Math.max(1, Math.round(res.account_baseline_48h));
  const baseline24h = Math.max(1, Math.round(res.account_baseline_48h * VIEWS_24H_OVER_48H));
  const anchorViews7d = Math.max(1, Math.round(res.account_baseline_48h * VIEWS_7D_OVER_48H));

  const low48h = Math.max(1, Math.round(res.quantiles_48h.p25));
  const high48h = Math.max(views48h, Math.round(res.quantiles_48h.p75));
  const low24h = Math.max(1, Math.round(low48h * VIEWS_24H_OVER_48H));
  const high24h = Math.max(views24h, Math.round(high48h * VIEWS_24H_OVER_48H));
  const low7d = Math.max(1, Math.round(low48h * VIEWS_7D_OVER_48H));
  const high7d = Math.max(views7d, Math.round(high48h * VIEWS_7D_OVER_48H));

  // Bug 8 fix: keep top 3 factor reasons AND prepend pinned notice without dropping the 3rd factor!
  const factorReasons = res.top_factors.slice(0, 3).map((factor) => factor.label);
  if (factorReasons.length === 0) {
    factorReasons.push(
      useHistory
        ? "Nothing here stands out either way, so this matches your recent Empirical Bayes baseline"
        : "Nothing here stands out either way, so this matches a typical post for an account this size"
    );
  }
  const reasons = input.pinned
    ? [
        "Pinned: pinned posts get views the writing did not earn, so this is flagged separately",
        ...factorReasons,
      ]
    : factorReasons;

  return {
    baseline24h,
    baseline48h,
    views24h,
    views48h,
    views48hMedian: Math.max(1, Math.round(res.views_48h_median)),
    views7d,
    low24h,
    high24h,
    low48h,
    high48h,
    low7d,
    high7d,
    breakoutPct: clamp(Math.round(res.breakout_prob * 100), 1, 45),
    flopRiskPct: clamp(Math.round(res.flop_risk_prob * 100), 1, 95),
    lift: roundClean(res.content_lift, 2),
    factors: res.top_factors,
    reasons,
    pinned: Boolean(input.pinned),
    followerTier: followerTier(input.followers),
    anchor: useHistory ? "history" : "followers",
    historyPosts: windowLen,
    anchorViews48h: baseline48h,
    anchorViews7d,
  };
}

function compact(value: number): string {
  if (value >= 10_000) return `${Math.round(value / 1_000)}k`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(value);
}

export function formatScoreLine(score: PostScore): string {
  return `About ${compact(score.low48h)} to ${compact(score.high48h)} views in 48 hours (${compact(score.views48h)} expected, ${compact(score.views24h)} at 24h, ${compact(score.views7d)} at 7d) | ${score.breakoutPct}% breakout chance`;
}

export function formatScoreBasis(score: PostScore): string {
  const start =
    score.anchor === "history"
      ? `Starting point: your last ${score.historyPosts} settled posts anchor near ${compact(score.anchorViews48h)} 48h views.`
      : `Starting point: ${score.followerTier} typically gets about ${compact(score.baseline48h)} 48h views.`;
  return `${score.reasons.join(". ")}. ${start}`;
}

/**
 * Error as a share of the real view count: |guess - actual| / max(actual, 10).
 * Validates finite non-negative guess and actual (fixes Bug 9).
 */
export function relativeError(
  guess: number,
  actual: number | null | undefined
): number | null {
  if (
    typeof guess !== "number" ||
    !Number.isFinite(guess) ||
    guess < 0 ||
    actual == null ||
    typeof actual !== "number" ||
    !Number.isFinite(actual) ||
    actual < 0
  ) {
    return null;
  }
  return Math.abs(guess - actual) / Math.max(actual, 10);
}
