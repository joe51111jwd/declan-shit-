/**
 * Score box: a guess at how many views a post gets, built as
 *   anchor (the account's own recent median views, else a table by follower count) x lift (what this post changes).
 * Never certain: breakout chance stays between 1% and 30%, views never print as zero.
 */

export type MediaKind = "photo" | "video" | "gif" | null;

export type ScoreInput = {
  text: string;
  followers: number | null | undefined;
  hasMedia?: boolean;
  /** Kind of attachment. Wins over hasMedia when given. */
  mediaKind?: MediaKind;
  photoCount?: number;
  /** Views of the account's own earlier original posts, oldest first. Non-finite or <= 0 entries are ignored. */
  pastViews?: number[];
  /** Accepted for old callers. Hour of day showed no effect in the data, so it is unused. */
  localHour?: number | null;
  /** Pinned posts get views for reasons that have nothing to do with the writing. Flagged, kept out of training. */
  pinned?: boolean;
  /** True when the text matches something trending right now. */
  trendMatch?: boolean;
};

export type ScoreFactor = { id: string; label: string; lift: number };

export type PostScore = {
  baseline24h: number;
  views24h: number;
  views7d: number;
  /** Range shown to people, always wider than the point guess. */
  low24h: number;
  high24h: number;
  low7d: number;
  high7d: number;
  /** Chance of far beating the baseline, as a whole percent from 1 to 30. */
  breakoutPct: number;
  lift: number;
  factors: ScoreFactor[];
  reasons: string[];
  pinned: boolean;
  followerTier: string;
  anchor: "history" | "followers";
  /** How many past posts the anchor used. 0 on the follower fallback. */
  historyPosts: number;
  /** The typical settled 7-day views the guess starts from. */
  anchorViews7d: number;
};

/** Typical settled 7-day views by follower count, measured on 1,000 random X posts. */
const BASELINE_ANCHORS_7D: Array<[followers: number, views: number]> = [
  [0, 6],
  [10, 14],
  [30, 25],
  [100, 45],
  [300, 110],
  [1_000, 150],
  [3_000, 300],
  [10_000, 900],
  [30_000, 1_500],
  [100_000, 4_500],
  [1_000_000, 20_000],
];

/** Share of the first-week views that arrive in the first day: 7d = 24h x this. */
export const WEEK_OVER_DAY = 1.5;
/** Pull toward low when the guess starts from the account's own history. */
export const HISTORY_BIAS = 0.9;
/** Kept for old imports. */
export const CONSERVATIVE_BIAS = 0.85;
/**
 * Pull when the guess starts from follower count alone. The no-history path
 * leans low on purpose because it is only a follower-count guess.
 */
export const FALLBACK_BIAS = 0.85;
export const LIFT_FLOOR = 0.6;
export const LIFT_CEILING = 1.8;
export const MIN_HISTORY_POSTS = 5;
export const HISTORY_WINDOW = 30;

function baselineViews7d(followers: number | null | undefined) {
  const count = Math.max(0, Number.isFinite(followers) ? (followers as number) : 0);
  const last = BASELINE_ANCHORS_7D[BASELINE_ANCHORS_7D.length - 1];
  if (count >= last[0]) return last[1];
  for (let index = 1; index < BASELINE_ANCHORS_7D.length; index += 1) {
    const [x1, y1] = BASELINE_ANCHORS_7D[index];
    const [x0, y0] = BASELINE_ANCHORS_7D[index - 1];
    if (count <= x1) {
      const t = (count - x0) / (x1 - x0);
      return Math.exp(Math.log(y0) + t * (Math.log(y1) - Math.log(y0)));
    }
  }
  return last[1];
}

export function baselineViews24h(followers: number | null | undefined) {
  return baselineViews7d(followers) / WEEK_OVER_DAY;
}

export function followerTier(followers: number | null | undefined) {
  const count = Math.max(0, followers ?? 0);
  if (count < 100) return "under 100 followers";
  if (count < 1_000) return "100 to 1,000 followers";
  if (count < 10_000) return "1,000 to 10,000 followers";
  if (count < 100_000) return "10,000 to 100,000 followers";
  return "over 100,000 followers";
}

/** Views of stored posts, oldest first. Drops posts without a usable view count. The stored shape has no reply flag. */
export function pastViewsFromPosts(posts: Array<{ viewCount?: number | null; createdAt?: string | null }>): number[] {
  return posts
    .flatMap((post, index) => {
      const views = post.viewCount;
      if (typeof views !== "number" || !Number.isFinite(views) || views <= 0) return [];
      const time = post.createdAt ? new Date(post.createdAt).getTime() : NaN;
      return [{ views, time: Number.isNaN(time) ? null : time, index }];
    })
    .sort((a, b) => (a.time != null && b.time != null && a.time !== b.time ? a.time - b.time : a.index - b.index))
    .map((item) => item.views);
}

function usable(pastViews: number[] | undefined) {
  return (pastViews ?? []).filter((value) => typeof value === "number" && Number.isFinite(value) && value > 0);
}

function median(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length / 2;
  return sorted.length % 2 ? sorted[Math.floor(mid)] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function quantile(values: number[], q: number) {
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

const URL_PATTERN = /https?:\/\/\S+|\bwww\.\S+/gi;
const GROK = /(^|\s)@grok\b/i;
const CONNECT = /\b(let'?s connect|drop (?:a )?(?:follow|your)|follow (?:me|for)|dm me|link in bio)\b/i;

/** Each check adds a small lift near 1.0, or nothing. Lifts multiply. */
export function factorsFor(input: ScoreInput): ScoreFactor[] {
  const text = input.text.trim();
  const out: ScoreFactor[] = [];
  const add = (id: string, label: string, lift: number) => out.push({ id, label, lift });
  const chars = text.replace(URL_PATTERN, "").trim().length;

  if (input.mediaKind === "video") add("video", "Video holds people for longer, and X rewards posts people stay with", 1.25);
  else if (input.mediaKind === "photo" && (input.photoCount ?? 1) >= 2) add("photos", "Several pictures give people more to look at", 1.08);
  else if (input.mediaKind === "gif") add("gif", "GIFs have tended to get a little less than other posts", 0.95);

  if (text.includes("?")) add("question", "A question gives people a reason to reply", 1.05);

  if (chars < 40) add("length", "Very short posts give people little to stay on", 0.9);
  else if (chars >= 280) add("length", "A longer post people read all the way through tends to get shown to more people", 1.15);
  else if (chars >= 140) add("length", "A post people read to the end tends to get shown to more people", 1.15);

  const past = usable(input.pastViews);
  if (past.length >= MIN_HISTORY_POSTS) {
    const logs = past.map((value) => Math.log(1 + value));
    const recent = logs.slice(-3);
    const earlier = logs.slice(0, -3);
    const diff = recent.reduce((a, b) => a + b, 0) / recent.length - median(earlier);
    if (diff > 0.2) add("momentum", "Your last few posts beat your usual, so you are on a roll", 1.1);
    else if (diff < -0.2) add("momentum", "Your last few posts came in under your usual", 0.85);
  }

  if (GROK.test(text)) add("grok", "Tagging @grok can pull in a reply and some extra reach", 1.2);
  if (CONNECT.test(text)) add("ask", "Asking for follows or connections reads as an ask, and gets less spread", 0.75);
  if (input.trendMatch) add("trend", "Matches something people are searching for right now", 1.25);
  return out;
}

function round(value: number) {
  if (value >= 1_000) return Math.round(value / 50) * 50;
  if (value >= 100) return Math.round(value / 5) * 5;
  return Math.max(1, Math.round(value));
}

export function scorePost(input: ScoreInput): PostScore {
  const past = usable(input.pastViews);
  const useHistory = past.length >= MIN_HISTORY_POSTS;
  const window = useHistory ? past.slice(-HISTORY_WINDOW) : [];
  const anchor7d = useHistory ? median(window) : baselineViews7d(input.followers);
  const baseline24h = anchor7d / WEEK_OVER_DAY;
  const factors = factorsFor(input);
  const product = factors.reduce((total, factor) => total * factor.lift, 1);
  const lift = Math.min(LIFT_CEILING, Math.max(LIFT_FLOOR, product)) * (useHistory ? HISTORY_BIAS : FALLBACK_BIAS);
  const views7d = Math.max(1, anchor7d * lift);
  const views24h = Math.max(1, views7d / WEEK_OVER_DAY);
  let lowRatio = useHistory ? 0.55 : 0.5;
  let highRatio = useHistory ? 1.9 : 2.0;
  if (window.length >= 8) {
    const mid = median(window);
    lowRatio = Math.min(0.7, Math.max(0.3, quantile(window, 0.2) / mid));
    highRatio = Math.min(3.5, Math.max(1.5, quantile(window, 0.8) / mid));
  }
  // Breakout: a small standing chance for any post, nudged by lift. Capped well below certain.
  const breakoutPct = Math.min(30, Math.max(1, Math.round(2 * lift * lift * (baseline24h < 100 ? 1.5 : 1))));
  const reasons = [...factors]
    .sort((a, b) => Math.abs(Math.log(b.lift)) - Math.abs(Math.log(a.lift)))
    .slice(0, 3)
    .map((factor) => factor.label);
  if (reasons.length === 0) reasons.push(useHistory ? "Nothing here stands out either way, so this is what a typical post from you gets" : "Nothing here stands out either way, so this is what a typical post from an account this size gets");
  if (input.pinned) reasons.unshift("Pinned: pinned posts get views the writing did not earn, so this is not counted when the guesser learns");
  return {
    baseline24h: round(baseline24h),
    views24h: round(views24h),
    views7d: round(views7d),
    low24h: round(views24h * lowRatio),
    high24h: round(views24h * highRatio),
    low7d: round(views7d * lowRatio),
    high7d: round(views7d * highRatio),
    breakoutPct,
    lift: Math.round(lift * 100) / 100,
    factors,
    reasons: reasons.slice(0, 3),
    pinned: Boolean(input.pinned),
    followerTier: followerTier(input.followers),
    anchor: useHistory ? "history" : "followers",
    historyPosts: window.length,
    anchorViews7d: round(anchor7d),
  };
}

function compact(value: number) {
  if (value >= 10_000) return `${Math.round(value / 1_000)}k`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(value);
}

export function formatScoreLine(score: PostScore) {
  return `About ${compact(score.low24h)} to ${compact(score.high24h)} views in 24 hours, ${compact(score.low7d)} to ${compact(score.high7d)} in 7 days · ${score.breakoutPct}% chance it takes off`;
}

export function formatScoreBasis(score: PostScore) {
  const start = score.anchor === "history"
    ? `Starting point: your last ${score.historyPosts} posts usually get about ${compact(score.anchorViews7d)} views.`
    : `Starting point: ${score.followerTier} usually gets about ${compact(score.baseline24h)} views a day.`;
  return `${score.reasons.join(". ")}. ${start}`;
}

/** Error as a share of the real number, for the track record. Null when there is nothing real to compare. */
export function relativeError(guess: number, actual: number | null | undefined) {
  if (actual == null || !Number.isFinite(actual)) return null;
  return Math.abs(guess - actual) / Math.max(actual, 10);
}
