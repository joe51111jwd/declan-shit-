import assert from "node:assert/strict";
import * as legacy from "./sprout-post-predictor-legacy.ts";
import * as v2 from "./sprout-predictor-v2.ts";

let passed = 0;
let failed = 0;

async function test(name, fn) {
  try {
    await fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed += 1;
    console.error(`FAIL  ${name}`);
    console.error(`      ${err?.stack ?? err}`);
  }
}

console.log("=== Sprout Post Predictor v2 Verification Suite (Node " + process.version + ") ===\n");

// ---------------------------------------------------------------------------
// 1. ALL 9 VERIFIED BUG FIXES VS LEGACY
// ---------------------------------------------------------------------------

await test("Bug 1: hasMedia fallback wired up + single-photo 1.04x lift", () => {
  const legacyRes = legacy.factorsFor({
    text: "A normal post of reasonable medium length right here",
    followers: 500,
    hasMedia: true,
  });
  assert.equal(legacyRes.length, 0, "legacy had dead hasMedia");

  const v2Fallback = v2.factorsFor({
    text: "A normal post of reasonable medium length right here",
    followers: 500,
    hasMedia: true,
  });
  const photoFactor = v2Fallback.find((f) => f.id === "photo");
  assert.ok(photoFactor, "v2 must emit photo factor when hasMedia=true");
  assert.equal(photoFactor.lift, 1.04);

  const v2Single = v2.factorsFor({
    text: "A normal post of reasonable medium length right here",
    followers: 500,
    mediaKind: "photo",
    photoCount: 1,
  });
  assert.equal(v2Single.find((f) => f.id === "photo")?.lift, 1.04);

  const v2Multi = v2.factorsFor({
    text: "A normal post of reasonable medium length right here",
    followers: 500,
    mediaKind: "photo",
    photoCount: 3,
  });
  assert.equal(v2Multi.find((f) => f.id === "photos")?.lift, 1.12);
});

await test("Bug 2: '?' check runs AFTER URL stripping (fixes ?utm=... bug)", () => {
  const urlWithQuery = "Check out this benchmark writeup https://example.com/post?utm_source=x&ref=123";
  assert.ok(
    legacy.factorsFor({ text: urlWithQuery, followers: 500 }).some((f) => f.id === "question"),
    "legacy falsely fired question on URL query string"
  );
  assert.equal(
    v2.factorsFor({ text: urlWithQuery, followers: 500 }).some((f) => f.id === "question"),
    false,
    "v2 must NOT fire question on ? inside URL"
  );
  assert.equal(
    v2.factorsFor({ text: "What do you think? https://example.com/post", followers: 500 }).some(
      (f) => f.id === "question"
    ),
    true,
    "v2 must still fire question on real '?' in clean text"
  );
});

await test("Bug 3: transitive comparator in pastViewsFromPosts (deterministic even with null/invalid dates)", () => {
  const input = [
    { viewCount: 100, createdAt: "2026-01-10T10:00:00Z" },
    { viewCount: 200, createdAt: null },
    { viewCount: 300, createdAt: "2026-01-01T10:00:00Z" },
    { viewCount: 400, createdAt: "2026-01-05T10:00:00Z" },
    { viewCount: 0, createdAt: "2026-01-03T10:00:00Z" },
    { viewCount: 500, createdAt: "not-a-date" },
    { viewCount: -5, createdAt: "2026-01-02T10:00:00Z" },
    { viewCount: Number.NaN, createdAt: "2026-01-02T10:00:00Z" },
  ];
  const out = v2.pastViewsFromPosts(input);
  // Valid dated posts strictly sorted ascending: Jan 1 (300), Jan 3 (0), Jan 5 (400), Jan 10 (100), then undated in input order: 200, 500
  assert.deepEqual(out, [300, 0, 400, 100, 200, 500]);
});

await test("Bug 4: momentum uses ONLY the recent 30-post window (no all-time history leak)", () => {
  const flatRecent = [...Array(40).fill(50), ...Array(30).fill(500)];
  assert.ok(
    legacy.factorsFor({ text: "Normal medium length post with enough characters", followers: 1000, pastViews: flatRecent }).some(
      (f) => f.id === "momentum"
    ),
    "legacy leaked all-time history into momentum"
  );
  assert.equal(
    v2.factorsFor({ text: "Normal medium length post with enough characters", followers: 1000, pastViews: flatRecent }).some(
      (f) => f.id === "momentum"
    ),
    false,
    "v2 must NOT fire momentum when the last 30 posts are flat"
  );
});

await test("Bug 5: distinct 140-279 (1.09x) vs >=280 Note Tweet (1.18x) length lift", () => {
  const text160 = "a".repeat(160);
  const text320 = "b".repeat(320);
  const f160 = v2.factorsFor({ text: text160, followers: 500 }).find((f) => f.id === "length");
  const f320 = v2.factorsFor({ text: text320, followers: 500 }).find((f) => f.id === "length");
  assert.equal(f160?.lift, 1.09);
  assert.equal(f320?.lift, 1.18);
  assert.ok(f320.lift > f160.lift);
});

await test("Bug 6: followerTier(NaN) guarded via Number.isFinite", () => {
  assert.equal(legacy.followerTier(Number.NaN), "over 100,000 followers");
  assert.equal(v2.followerTier(Number.NaN), "under 100 followers");
  assert.equal(v2.followerTier(Number.POSITIVE_INFINITY), "under 100 followers");
  assert.equal(v2.followerTier(null), "under 100 followers");
  assert.equal(v2.followerTier(undefined), "under 100 followers");
  assert.equal(v2.followerTier(5_000), "1,000 to 10,000 followers");
});

await test("Bug 7: power-law log-log interpolation calibrated to random X medians", () => {
  assert.ok(Math.abs(v2.baselineViews48h(0) - 12) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(10) - 16) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(100) - 27) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(300) - 35) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(1_000) - 75) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(3_000) - 140) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(10_000) - 350) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews48h(20_000) - 720) < 1e-6);

  // Verify concave power-law interpolation at 5,000 (between 3k->140 and 10k->350)
  // Power-law gives ~206.5; linear-x/log-y convex interpolation would underestimate at ~184.5.
  const b5k = v2.baselineViews48h(5_000);
  assert.ok(b5k > 200 && b5k < 215, `expected power-law ~206.5 at 5k, got ${b5k}`);
  assert.ok(Math.abs(v2.baselineViews7d(1_000) - 75 * 1.04) < 1e-6);
  assert.ok(Math.abs(v2.baselineViews24h(1_000) - 75 * 0.89) < 1e-6);
});

await test("Bug 8: pinned: true preserves all 3 factor reasons without truncating the 3rd", () => {
  const input = {
    text: "Why does X algorithm weight click dwell time so heavily across small accounts? " + "details ".repeat(35) + "@grok",
    followers: 2_000,
    mediaKind: "video",
    trendMatch: true,
    pinned: true,
  };
  const legacyScore = legacy.scorePost(input);
  assert.equal(legacyScore.reasons.length, 3, "legacy truncated 3rd factor when pinned");

  const v2Score = v2.scorePost(input);
  assert.equal(v2Score.pinned, true);
  assert.ok(v2Score.reasons[0].startsWith("Pinned:"));
  assert.equal(v2Score.reasons.length, 4, "v2 must keep pinned note + all 3 top factor reasons");
});

await test("Bug 9: relativeError validates finite non-negative guess and actual", () => {
  assert.equal(v2.relativeError(Number.NaN, 100), null);
  assert.equal(v2.relativeError(-10, 100), null);
  assert.equal(v2.relativeError(Number.POSITIVE_INFINITY, 100), null);
  assert.equal(v2.relativeError(100, -5), null);
  assert.equal(v2.relativeError(100, null), null);
  assert.equal(v2.relativeError(100, undefined), null);
  assert.equal(v2.relativeError(15, 5), 1.0); // |15 - 5| / max(5, 10) = 1.0
  assert.equal(v2.relativeError(120, 100), 0.2);
});

// ---------------------------------------------------------------------------
// 2. WAVE 1-4 MATHEMATICAL BREAKTHROUGHS IN scorePostV2
// ---------------------------------------------------------------------------

await test("Horizon ratios: native views_48h with 24h=0.89*48h and 7d=1.04*48h", () => {
  const res = v2.scorePostV2({
    draft: {
      text: "Testing the native 48-hour view target horizon on a normal standalone post.",
      post_type: "original",
      scheduled_at_utc: "2026-12-12T12:00:00Z",
    },
    account: { followers_count: 2_500 },
    history: [
      { post_id: "1", created_at_utc: "2026-12-01T12:00:00Z", views: 220, is_settled_48h: true },
      { post_id: "2", created_at_utc: "2026-12-03T12:00:00Z", views: 260, is_settled_48h: true },
      { post_id: "3", created_at_utc: "2026-12-05T12:00:00Z", views: 190, is_settled_48h: true },
      { post_id: "4", created_at_utc: "2026-12-07T12:00:00Z", views: 310, is_settled_48h: true },
      { post_id: "5", created_at_utc: "2026-12-09T12:00:00Z", views: 240, is_settled_48h: true },
    ],
  });
  assert.ok(Math.abs(res.views_24h - res.views_48h * 0.89) <= 0.05);
  assert.ok(Math.abs(res.views_7d - res.views_48h * 1.04) <= 0.05);
  assert.ok(res.quantiles_48h.p10 <= res.quantiles_48h.p25);
  assert.ok(res.quantiles_48h.p25 <= res.quantiles_48h.p50);
  assert.ok(res.quantiles_48h.p50 <= res.quantiles_48h.p75);
  assert.ok(res.quantiles_48h.p75 <= res.quantiles_48h.p90);
});

await test("Strict 48-hour settlement gap + future mutation canary (0.0 diff on views, cadence preserved)", () => {
  const baseReq = {
    draft: {
      text: "A clean standalone draft post checking strict causal isolation at prediction time.",
      post_type: "original",
      scheduled_at_utc: "2026-12-12T12:00:00Z",
    },
    account: { followers_count: 1_500 },
    history: [
      { post_id: "s1", created_at_utc: "2026-12-05T12:00:00Z", views: 140 },
      { post_id: "s2", created_at_utc: "2026-12-07T12:00:00Z", views: 180 },
      { post_id: "s3", created_at_utc: "2026-12-09T12:00:00Z", views: 160 },
      // Inside 48h settlement gap (3 minutes before scheduled_at_utc!)
      { post_id: "u1", created_at_utc: "2026-12-12T11:57:00Z", views: 12, likes: 1 },
      // Future post (after scheduled_at_utc)
      { post_id: "f1", created_at_utc: "2026-12-12T14:00:00Z", views: 50 },
    ],
  };

  const mutatedReq = structuredClone(baseReq);
  mutatedReq.history[3].views = 999_999_999; // mutate unsettled gap post views
  mutatedReq.history[3].likes = 50_000_000;
  mutatedReq.history[4].views = 888_888_888; // mutate future post views

  const r1 = v2.scorePostV2(baseReq);
  const r2 = v2.scorePostV2(mutatedReq);

  assert.equal(r1.views_48h, r2.views_48h, "unsettled (<48h) and future views MUST have 0.0 effect");
  assert.equal(r1.account_baseline_48h, r2.account_baseline_48h);
  assert.equal(r1.metadata.settled_history_n, 3);
  assert.equal(r1.metadata.unsettled_history_n, 1);
  // Crucially, the 3-minute-prior unsettled post timestamp STILL triggered burst_5m cadence!
  assert.ok(
    r1.top_factors.some((f) => f.id === "burst_5m" && f.lift === 0.88),
    "unsettled post timestamp must still inform 5-minute burst cadence"
  );
});

await test("Cold-start 0..6 smooth Empirical Bayes continuity (eliminates legacy 45x cliff at N=5)", () => {
  const highViews = [5_000, 4_800, 5_200, 4_900, 5_100, 5_050];
  const legacy4 = legacy.scorePost({ text: "Steady post of normal length here for testing", followers: 500, pastViews: highViews.slice(0, 4) }).views7d;
  const legacy5 = legacy.scorePost({ text: "Steady post of normal length here for testing", followers: 500, pastViews: highViews.slice(0, 5) }).views7d;
  assert.ok(legacy5 / legacy4 > 30, `legacy cliff verified (${legacy5 / legacy4}x)`);

  const v2Series = [0, 1, 2, 3, 4, 5, 6].map(
    (n) =>
      v2.scorePost({
        text: "Steady post of normal length here for testing",
        followers: 500,
        pastViews: highViews.slice(0, n),
      }).views48h
  );
  for (let i = 1; i < v2Series.length; i += 1) {
    assert.ok(
      v2Series[i] >= v2Series[i - 1],
      `cold-start curve should be non-decreasing as high-view history arrives: ${v2Series.join(", ")}`
    );
  }
  const jump4to5 = v2Series[5] / v2Series[4];
  assert.ok(jump4to5 < 2.5, `v2 eliminates cliff at N=5 (ratio 4->5 = ${jump4to5.toFixed(2)}x, series=${v2Series.join(",")})`);
});

await test("Regime-drop protection (@topnewsbycpac promo-to-organic collapse)", () => {
  const now = Date.parse("2026-12-12T12:00:00Z");
  const history = [];
  // 20 promoted posts 12-30 days ago at ~37,000 views
  for (let i = 0; i < 20; i += 1) {
    const t = new Date(now - (30 - i * 0.9) * 86_400_000).toISOString();
    history.push({ post_id: `promo_${i}`, created_at_utc: t, views: 37_000, post_type: "original" });
  }
  // 3 recent settled organic posts 3-5 days ago at 4-8 views
  history.push({ post_id: "org_1", created_at_utc: new Date(now - 5 * 86_400_000).toISOString(), views: 6, post_type: "original" });
  history.push({ post_id: "org_2", created_at_utc: new Date(now - 4 * 86_400_000).toISOString(), views: 4, post_type: "original" });
  history.push({ post_id: "org_3", created_at_utc: new Date(now - 3 * 86_400_000).toISOString(), views: 8, post_type: "original" });

  const legacyPred = legacy.scorePost({
    text: "Normal organic update after promoted campaign ended.",
    followers: 246,
    pastViews: history.map((h) => h.views),
  }).views7d;

  const v2Pred = v2.scorePostV2({
    draft: {
      text: "Normal organic update after promoted campaign ended.",
      post_type: "original",
      scheduled_at_utc: new Date(now).toISOString(),
    },
    account: { followers_count: 246 },
    history,
  });

  assert.ok(legacyPred > 25_000, `legacy stayed trapped at promo level (${legacyPred})`);
  assert.ok(
    v2Pred.views_48h < 50,
    `v2 time-decayed 1/max(y,10) weighted median must snap down cleanly (got ${v2Pred.views_48h})`
  );
});

await test("Asymmetric Left/Right Semivariance avoids Left-Semivariance over-shrinkage trap", () => {
  const tightBulk = Array(23).fill(300);
  const viralRightTail = [...Array(21).fill(300), 4_000, 12_000];
  const reqTight = {
    draft: { text: "Solid informative post about engineering benchmarks on X.", post_type: "original" },
    account: { followers_count: 5_000 },
    history: tightBulk.map((views, i) => ({ post_id: `t${i}`, views, is_settled_48h: true })),
  };
  const reqViral = {
    draft: { text: "Solid informative post about engineering benchmarks on X.", post_type: "original" },
    account: { followers_count: 5_000 },
    history: viralRightTail.map((views, i) => ({ post_id: `v${i}`, views, is_settled_48h: true })),
  };

  const rTight = v2.scorePostV2(reqTight);
  const rViral = v2.scorePostV2(reqViral);
  assert.ok(
    rViral.uncertainty_sigma_right > rViral.uncertainty_sigma_left * 1.4,
    `expected right semivariance >> left semivariance (${rViral.uncertainty_sigma_right} vs ${rViral.uncertainty_sigma_left})`
  );
  // Symmetric e^(-sigma_sym^2) would crash views_48h by >40%; asymmetric sigma_L keeps it stable within 15%!
  const ratio = rViral.views_48h / rTight.views_48h;
  assert.ok(ratio > 0.85 && ratio < 1.15, `asymmetric decoder avoids viral over-shrinkage (ratio=${ratio.toFixed(3)})`);
});

await test("Real-X Flop Cliffs: leading '@' vs '.@', self-thread pos, lang mismatch, PROMOTES_* bait", () => {
  const baseHist = [200, 220, 180, 240, 210, 195].map((views, i) => ({
    post_id: `h${i}`,
    views,
    lang: "en",
    is_settled_48h: true,
  }));

  const normal = v2.scorePostV2({
    draft: { text: "Clean original post about software architecture and metrics.", post_type: "original", lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const leadingAt = v2.scorePostV2({
    draft: { text: "@someone Clean original post about software architecture and metrics.", post_type: "original", lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const dotAt = v2.scorePostV2({
    draft: { text: ".@someone Clean original post about software architecture and metrics.", post_type: "original", lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const threadPos2 = v2.scorePostV2({
    draft: { text: "Second tweet in self-thread continuing the breakdown.", post_type: "thread_continuation", thread_position: 2, lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const threadPos5 = v2.scorePostV2({
    draft: { text: "Fifth tweet in self-thread continuing the breakdown.", post_type: "thread_continuation", thread_position: 5, lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const langMismatch = v2.scorePostV2({
    draft: { text: "Hola amigos una publicacion en otro idioma para probar.", post_type: "original", lang: "es" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });
  const bait = v2.scorePostV2({
    draft: { text: "Comment below and retweet if you agree with this take!", post_type: "original", lang: "en" },
    account: { followers_count: 3_000 },
    history: baseHist,
  });

  assert.equal(leadingAt.top_factors.find((f) => f.id === "leading_mention")?.lift, 0.62);
  assert.equal(dotAt.top_factors.some((f) => f.id === "leading_mention"), false);
  assert.ok(leadingAt.views_48h < dotAt.views_48h * 0.7);

  assert.equal(threadPos2.top_factors.find((f) => f.id === "self_thread_cliff")?.lift, 0.15);
  assert.equal(threadPos5.top_factors.find((f) => f.id === "self_thread_cliff")?.lift, 0.05);
  assert.ok(threadPos2.views_48h < normal.views_48h * 0.25);
  assert.ok(threadPos5.views_48h < threadPos2.views_48h);

  assert.equal(langMismatch.top_factors.find((f) => f.id === "lang_mismatch")?.lift, 0.82);
  assert.equal(bait.top_factors.find((f) => f.id === "engagement_bait")?.lift, 0.78);
});

await test("Reply conditioning: isBlue x parentFollowers + zero-API Snowflake reply speed", () => {
  // Construct two Twitter Snowflake IDs: parent at T0, fast reply at T0 + 2 min, slow reply at T0 + 12 hours
  const tParent = 1765540800000n; // 2025-12-12T12:00:00Z
  const epoch = v2.TWITTER_SNOWFLAKE_EPOCH_MS;
  const parentId = ((tParent - epoch) << 22n).toString();
  const fastReplyId = ((tParent + 120_000n - epoch) << 22n).toString();
  const slowReplyId = ((tParent + 12n * 3_600_000n - epoch) << 22n).toString();

  const hist = [100, 110, 95, 105, 120].map((views, i) => ({
    post_id: `o${i}`,
    views,
    post_type: "original",
    is_settled_48h: true,
  }));

  const blueFastBig = v2.scorePostV2({
    draft: {
      text: "Great analysis, here is the exact code path in Phoenix that controls this.",
      post_type: "reply",
      post_id: fastReplyId,
      conversation_id: parentId,
      reply_target: { post_id: parentId, author_followers: 250_000 },
    },
    account: { followers_count: 1_500, is_blue: true },
    history: hist,
  });

  const freeSlowMega = v2.scorePostV2({
    draft: {
      text: "Great analysis, here is the exact code path in Phoenix that controls this.",
      post_type: "reply",
      post_id: slowReplyId,
      conversation_id: parentId,
      reply_target: { post_id: parentId, author_followers: 2_000_000 },
    },
    account: { followers_count: 1_500, is_blue: false },
    history: hist,
  });

  assert.ok(
    blueFastBig.views_48h > freeSlowMega.views_48h * 2.5,
    `verified fast reply to 250k parent (${blueFastBig.views_48h}) should far exceed non-blue 12h late reply to 2M parent (${freeSlowMega.views_48h})`
  );
});

await test("No coarse 5/50 rounding quantization noise + formatScoreLine/Basis compatibility", () => {
  const s = v2.scorePost({
    text: "Clean standalone post testing smooth integer precision above 1000 views.",
    followers: 15_000,
    pastViews: [1_021, 1_023, 1_019, 1_025, 1_022, 1_020, 1_024, 1_021],
  });
  const line = v2.formatScoreLine(s);
  const basis = v2.formatScoreBasis(s);
  assert.ok(line.includes("48 hours"));
  assert.ok(basis.includes("Starting point:"));
  // Verify exact non-50-snapped precision is possible in scorePostV2
  const r = v2.scorePostV2({
    draft: { text: "Clean standalone post testing smooth precision above 1000 views." },
    account: { followers_count: 15_000 },
    history: [1_021, 1_023, 1_019, 1_025, 1_022, 1_020, 1_024, 1_021].map((views, i) => ({
      post_id: `p${i}`,
      views,
      is_settled_48h: true,
    })),
  });
  assert.notEqual(r.views_48h % 50, 0, `expected non-50-snapped precision, got ${r.views_48h}`);
});

await test("scorePostRemote: graceful fallback on failure + success with mocked API", async () => {
  const req = {
    draft: { text: "Testing remote API client with automatic local fallback." },
    account: { followers_count: 1_200 },
    history: [{ post_id: "1", views: 100, is_settled_48h: true }],
  };

  const fallbackRes = await v2.scorePostRemote(req, {
    apiUrl: "http://127.0.0.1:1",
    timeoutMs: 150,
    fetchImpl: async () => {
      throw new Error("ECONNREFUSED");
    },
  });
  assert.equal(fallbackRes.metadata.source, "local_ts_v2");
  assert.ok(fallbackRes.metadata.fallback_reason?.includes("ECONNREFUSED"));
  assert.ok(fallbackRes.views_48h >= 1);

  const remoteRes = await v2.scorePostRemote(req, {
    apiUrl: "http://mock-api.local",
    timeoutMs: 500,
    fetchImpl: async () =>
      new Response(
        JSON.stringify({
          views_48h: 77.5,
          views_48h_median: 102.0,
          views_24h: 68.98,
          views_7d: 80.6,
          metadata: { model_version: "python-super-ensemble-v1" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      ),
  });
  assert.equal(remoteRes.metadata.source, "remote_python_api");
  assert.equal(remoteRes.views_48h, 77.5);
  assert.equal(remoteRes.metadata.model_version, "python-super-ensemble-v1");
});

// ---------------------------------------------------------------------------
// 3. SYNTHETIC EDGE-CASE BENCHMARK: LEGACY scorePost VS v2 scorePostV2
// ---------------------------------------------------------------------------

await test("Edge-case benchmark: v2 slashes relativeError vs legacy on real-world failure modes", () => {
  const cases = [
    // Cold-start cliff (N=4)
    {
      label: "cold_start_n4",
      followers: 500,
      pastViews: [1800, 2100, 1950, 2200],
      text: "Normal breakdown post with enough characters for dwell.",
      post_type: "original",
      actual: 1900,
    },
    // Promo-to-organic collapse (@topnewsbycpac pattern)
    {
      label: "regime_drop",
      followers: 250,
      pastViews: [...Array(18).fill(35_000), 6, 4, 8],
      text: "Regular daily update after promo stopped.",
      post_type: "original",
      actual: 7,
    },
    // Self-thread continuation pos 2
    {
      label: "self_thread_pos2",
      followers: 2_000,
      pastViews: [280, 310, 250, 290, 320, 270],
      text: "2/ Continuing the breakdown right here with more detail.",
      post_type: "thread_continuation",
      thread_position: 2,
      actual: 35,
    },
    // Leading @mention cliff
    {
      label: "leading_at",
      followers: 2_000,
      pastViews: [250, 230, 270, 240, 260, 220],
      text: "@alice here is the exact chart from yesterday.",
      post_type: "original",
      actual: 95,
    },
    // Heavy-tailed volatile account (LogNormal + viral spikes)
    {
      label: "heavy_tail_volatile",
      followers: 4_000,
      pastViews: [45, 60, 55, 8_000, 70, 50, 15_000, 65, 48, 52],
      text: "Normal standalone observation on developer tools.",
      post_type: "original",
      actual: 52,
    },
  ];

  let legacySum = 0;
  let v2Sum = 0;
  const now = Date.parse("2026-12-12T12:00:00Z");

  for (const c of cases) {
    const leg = legacy.scorePost({
      text: c.text,
      followers: c.followers,
      pastViews: c.pastViews,
    }).views7d;
    const hist = c.pastViews.map((views, idx) => ({
      post_id: `b_${idx}`,
      created_at_utc: new Date(now - (c.pastViews.length - idx + 2) * 86_400_000).toISOString(),
      views,
      post_type: "original",
      is_settled_48h: true,
    }));
    const predV2 = v2.scorePostV2({
      draft: {
        text: c.text,
        post_type: c.post_type,
        thread_position: c.thread_position ?? null,
        scheduled_at_utc: new Date(now).toISOString(),
      },
      account: { followers_count: c.followers },
      history: hist,
    }).views_48h;

    const eLeg = v2.relativeError(leg, c.actual);
    const eV2 = v2.relativeError(predV2, c.actual);
    legacySum += eLeg;
    v2Sum += eV2;
    console.log(
      `      [${c.label}] actual=${c.actual} | legacy=${leg} (err=${(eLeg * 100).toFixed(1)}%) | v2=${predV2} (err=${(eV2 * 100).toFixed(1)}%)`
    );
  }

  const legMean = legacySum / cases.length;
  const v2Mean = v2Sum / cases.length;
  console.log(
    `      SUMMARY: legacy mean relErr = ${(legMean * 100).toFixed(1)}% | v2 mean relErr = ${(v2Mean * 100).toFixed(1)}% (${(legMean / v2Mean).toFixed(1)}x improvement)`
  );
  assert.ok(v2Mean < legMean / 5, "v2 must beat legacy by >5x across edge-case failure modes");
});

console.log(`\n=== Result: ${passed} passed, ${failed} failed ===`);
if (failed > 0) process.exit(1);
