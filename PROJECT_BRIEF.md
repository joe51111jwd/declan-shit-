# PROJECT BRIEF

The single source of truth for this project. It must be clear, specific, and free of contradictions. Once LOCKED it does not change except through `BRIEF_CHANGES.md`.

## Status

Status: DRAFT
Version: 0
Locked on: pending human lock
Locked by: pending human lock

> Agents: only edit this file while `Status: DRAFT`. When it says `Status: LOCKED`, do not touch it. Use `BRIEF_CHANGES.md`. If anything else conflicts with this brief, the brief wins: stop and flag it.

## 1. Goal
Build a fast, low-cost, strictly pre-publication (`t = 0`) X (Twitter) 48-hour post view predictor for unseen accounts under 20,000 followers that dramatically outperforms both each account's recent average and the legacy `sprout-post-predictor-only.ts` heuristic, packaged with a reproducible Python distributional ensemble service, a zero-dependency upgraded TypeScript drop-in module, and a leak-free real-X benchmark suite targeting Declan's $1,000 Post View Predictor Bounty.

## 2. Users
- **Declan (Bounty sponsor / Sprout product owner):** Runs our submitted code blindly on 1,000 brand-new X posts across at least 20 unseen accounts (`< 20,000` followers) over 14 days, locking in every prediction before publication and comparing against actual 48-hour view counts.
- **Sprout app backend & creators (via TypeScript or HTTP API):** Scores draft X posts before publishing to estimate expected 48-hour views, uncertainty bands (`p10`-`p90`), flop risk, breakout probability, and actionable post-craft factors.
- **James Camarota (Project owner):** Decides bounty strategy, approves brief lock/changes, and reviews benchmark evidence before submitting code.

## 3. Scope

**In scope**
- Strictly pre-publication (`t = 0`) 48-hour view count prediction for unseen X accounts under 20,000 followers (`original`, `quote`, `reply`, `thread_root`, `thread_continuation`), enforcing a strict 48-hour settlement gap on historical views (`t_j <= t_i - 48h` for outcomes; `t_i - 48h < t_j < t_i` cadence/text only).
- Distributional multi-family Python predictor (`src/x_view_predictor/`) combining LightGBM (MM-Majorized Log-MAPE + Asymmetric Flop Mixture), XGBoost (MM-Asymmetric), Copula + Online Per-Account Ridge TTA, and a compact Neural Distributional MLP pooled in CDF probability space (`LOP-CDF`) and decoded via exact `1 / max(Y, 10)` weighted median.
- FastAPI HTTP microservice (`POST /predict`, `POST /predict/sprout`, `GET /health`), Python CLI (`x-view-predictor`), and reproducible training/verification script (`scripts/train_production.py`).
- Zero-dependency upgraded TypeScript module (`ts/sprout-predictor-v2.ts`) fixing all 9 audited bugs in `sprout-post-predictor-only.ts`, porting native 48h scaling, 48h settlement gap, time-decayed Empirical Bayes anchors, asymmetric semivariance, and real-X flop cliffs, plus `scorePostRemote()` with automatic local fallback.
- Optional live enrichers (`api.fxtwitter.com/2/status/{id}` free reply/quote parent lookup; pluggable `TwitterAPIIOClient` reading `TWITTERAPI_IO_KEY` from env).
- Leak-free real-X offline evaluation harness with automated 5-test zero-leak canaries (`disjoint_accounts`, `follower_cap`, `draft_isolation`, `future_mutation`, `48h_settlement_gap`) and full multi-metric benchmark report (`docs/BENCHMARK_REPORT.md`).

**Out of scope (explicitly not doing)**
- Using any post-publication (`t > 0`) target metrics (1h/6h views, likes, replies, reposts) in `t = 0` prediction mode.
- Scraping X behind login walls, bypassing CAPTCHAs/anti-bot gates, or storing credentials/tokens in the repo.
- Paid LLM inference calls in the default prediction path (default compute runs locally on CPU under `$0.0001/post`).
- Evaluating or tuning against synthetic/fabricated view counts as a substitute for real X benchmarks.
- Frontend web UI or database hosting infrastructure for Sprout itself.

## 4. Stack

| Layer | Choice | Reason |
| --- | --- | --- |
| Core ML & API runtime | Python 3.12 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `pydantic`, `fastapi`, `uvicorn`, `httpx`) | Reproduces verified Wave 4 multi-family distributional ensemble on CPU in `<80 ms` p50 and `<$0.0001/post`. |
| Optional local NLP | `fastembed` (`minishlab/potion-base-8M`, 256d ONNX) + scikit-learn TF-IDF | Sub-millisecond semantic embeddings for `PostBased50Pct` coherence, draft-to-bio cosine, and `SAR-kNN` with automatic graceful fallback. |
| Optional neural training | PyTorch (CPU) exported to pure-NumPy inference weights | Enables neural distributional diversity (`N1`) with zero PyTorch startup overhead at runtime. |
| TypeScript drop-in & SDK | Zero-dependency TypeScript runnable natively in Node.js 22 (`ts/sprout-predictor-v2.ts`) | Drop-in compatibility with Sprout's existing TypeScript codebase plus resilient HTTP client (`scorePostRemote`) with local fallback. |
| Optional live X data | Free `api.fxtwitter.com/2/status/{id}` (parent lookup) + pluggable `TwitterAPI.io` (`$0.00015/post`) | Free public timeline endpoints return 404/429 in Dec 2026; TwitterAPI.io fits `<=$0.02/pred` even uncached (`~$0.00025` cached). |
| Quality & CI | `ruff`, `pytest`, Node 22 native test runner, GitHub Actions (`ci.yml`, `agent-docs-check.yml`) | Enforces lint, unit tests, Sprout parity, zero-leak canaries, and framework docs on every PR. |

## 5. Constraints
- **Target horizon:** Real 48-hour post view count, locked in strictly before the post goes live (`t = 0`).
- **Account population:** Unseen X accounts with strictly `< 20,000` followers (`>= 20` accounts, `>= 1,000` posts over 14 days).
- **Latency budget:** A few seconds or less per prediction (production target: `< 200 ms` p95 for Tier 1 caller-supplied history; `< 2.5 s` p95 for Tier 2 handle fetch).
- **Cost budget:** `<= $0.02` per prediction total (production compute `< $0.0001/post`; Tier 2 cached TwitterAPI.io `~$0.00025/post`).
- **Resource ceiling:** Single-core safe (`OMP_NUM_THREADS=1`, `n_jobs=1`), peak RAM `< 3.2 GB`, zero secrets committed.
- **Bounty ownership terms (if won):** Exclusive transfer of winning code/method upon passing Declan's live test and receiving `$1,000`; no partial payouts; if it does not pass, Declan does not keep or use the code.

## 6. Success criteria and definition of done
- [ ] **SC-1 (Accuracy bar, subject to Conflict #1 & #2 resolution):** Achieve the agreed accuracy target on unseen `<20k` accounts over a 14-day window (original bounty asks `<= 15%` average miss; verified real-X identical-twin physical floor is `24.9%-33.3%`, achieved `41.33%` `usc_orig` / `33.37%` 14d Bounty Mirror / `10.30%` `log1pMAPE` on `avp_tech`). Maps to `M2`, `M3`.
- [x] **SC-2 (Beat account recent average by `>= 2.5x`):** Achieved `4.53x` to `47.99x` lower `sprout_relative_error` than `recent_mean` across all 5 real X benchmarks and all window sizes `W in {10, 20, 30, all}` (while achieving positive within-account Spearman up to `+0.3826`). Maps to `M1`, `M2`.
- [x] **SC-3 (Outperform legacy Sprout predictor decisively):** Achieved `5.92x` lower error than `sprout_views48h_interp` on `usc_orig` (`244.78% -> 41.33%`), `22.69x` lower on `0..4` cold-start (`1077.54% -> 47.50%`), and fixed all 9 audited code bugs in `ts/sprout-predictor-v2.ts`. Maps to `M2`, `M3`.
- [x] **SC-4 (Speed & cost within budget):** Tier B2 runs in `~55 ms` p50 (`<80 ms`, single specialist `20.61 ms` p50) on 1 CPU core at `<$0.0001/post`; pure-TS v2 runs in `<0.2 ms` at `$0.00/post`. Maps to `M2`, `M3`.
- [x] **SC-5 (Zero data leakage verified automatically):** `5/5` official zero-leak canaries pass (`0.0` diff on future mutation and 48-hour settlement-gap mutation) plus strict 30-day continuous temporal holdout (`Sep 17-30` train -> `Oct 3-16` eval across 265 unseen accounts). Maps to `M1`, `M2`, `M3`.
- [ ] **SC-6 (Production packaging, CI, and human sign-off):** Python package (`ruff`, `pytest`, trained bundle) + TypeScript v2 test suite green in CI, and James resolves Conflict Check #1-#4 and approves locking this brief. Maps to `M0`, `M3`.

## 7. Glossary
- **SRE (`sprout_relative_error`):** Mean of `|pred - actual| / max(actual, 10)` from `sprout-post-predictor-only.ts` line 250.
- **Raw MAPE:** Mean of `|pred - actual| / actual` for `actual > 0` (no `max(actual, 10)` floor).
- **`log1pMAPE`:** Mean of `|log1p(pred) - log1p(actual)| / log1p(actual)`.
- **48-hour settlement gap:** Strict causal rule when predicting a post at time `t_i`: prior posts with `t_j <= t_i - 48h` expose views and engagement metrics; posts in `(t_i - 48h, t_i)` expose timestamps, post type, and text ONLY (their 48h views are not yet settled at `t_i`).
- **Identical-twin physical floor (`DeconvEmp*`):** Model-free irreducible Bayes error measured from pairs of identical posts made by the same `<20k` human account with identical post type, media kind, and normalized text within 14 days.
- **`LOP-CDF`:** Linear Opinion Pool in cumulative distribution space: combine each model's 21-quantile predictive distribution first, then decode ONCE via exact `1 / max(Y, 10)` weighted median.
- **FWL centering:** Frisch-Waugh-Lovell strictly causal account-relative feature centering (`x - causal_past_mean_u(x)`), using zero target labels.
- **Tier 1 / Tier 2 input modes:** Tier 1 accepts caller-supplied account history (`$0` data fetch); Tier 2 accepts a handle and fetches history via a cached external provider.

## 8. Conflict check

Required before locking. List every ambiguity, gap, and contradiction found in this brief and in the user's inputs, then resolve each one with the user. No open items may remain at lock time.

| # | Issue found | Resolution | Resolved with, on |
| --- | --- | --- | --- |
| 1 | **Physical impossibility of `<= 15%` raw average miss at `t = 0`:** Bounty asks for `<= 15%` average miss on raw 48-hour views before posting across 1,000 posts on `>= 20` unseen `<20k` accounts. Three independent proofs establish an irreducible physical floor of `24.9%-33.3%` on real X originals (`30.8%-47.9%` all non-RT / tech): (a) real-X identical-twin pairs (`24.91%-33.33%`), (b) `0 / 3,948` random `<20k` accounts meet the analytical `sigma <= 0.189` ceiling, and (c) X's live `author_cold_start.rs` Beta-Bernoulli Thompson Sampling + `1fav`/`32fav` cascade gates. | **OPEN.** Awaiting James's decision among 3 options in `docs/BENCHMARK_REPORT.md` & `CHAT.md` `M-0002`: (1) renegotiate bounty target with Declan to physically valid `t = 0` bar (`SRE <= 40%` + `>= 5x` vs mean + `spearman_u >= 0.25`) or `log1pMAPE <= 15%`; (2) add `t = +1h/+6h` early-cascade velocity mode; (3) ship Tier B2 + TS v2 directly as a `5.9x` Sprout upgrade. | Pending (`CHAT.md` `M-0002`) |
| 2 | **Exact evaluation formula ambiguity:** The bounty text says "average miss has to be 15% or less from the real view count" and "2.5x more accurate than just guessing each account's normal recent average", while the attached `sprout-post-predictor-only.ts` defines `relativeError = |guess - actual| / max(actual, 10)`. Unclear whether Declan's harness grades `SRE` (`max(y, 10)`), raw MAPE (`1/y`), or log-scale MAPE, and whether "normal recent average" is arithmetic mean (`4.53x-47.99x` beaten) or median. | **OPEN.** Confirm exact scoring formula and baseline definition with Declan before final submission. Our model outputs both `views_48h` (exact `1/max(Y,10)` Bayes minimizer) and `views_48h_median` (`q50`, optimal for `sMAPE`/`WAPE`/`logMAE`/`log1pMAPE`). | Pending (`CHAT.md` `M-0002`) |
| 3 | **Live judging account-history data source vs `$0.02/pred` cap:** Free unauthenticated X user timeline endpoints (`fxtwitter` profiles, `syndication`) return `404`/`429` as of Dec 2026. Official X API v2 costs `~$0.16` cold per 30-post fetch (`8x` over `$0.02` unless cached across `>= 10` predictions). Unclear whether Declan's runner passes account history from Sprout's DB (Tier 1, `$0.00`) or expects handle-only fetching via a paid provider like TwitterAPI.io (`~$0.00025/pred` cached). | **OPEN.** Clarify with Declan whether the judging interface supplies historical posts or a bare handle + API key. Both Tier 1 and Tier 2 (`TwitterAPIIOClient`) are implemented. | Pending (`CHAT.md` `M-0002`) |
| 4 | **Runtime delivery format:** Sprout's reference file is standalone TypeScript (`sprout-post-predictor-only.ts`), while the full 5-family distributional super-ensemble runs in Python (`<60 ms` FastAPI/CLI) with a TypeScript client + local fallback (`ts/sprout-predictor-v2.ts`). Unclear whether Declan's runner accepts a Python package/container or strictly requires standalone Node/TypeScript. | **OPEN.** Confirm runtime preference with Declan. Both deliverables are built and tested in this repo. | Pending (`CHAT.md` `M-0002`) |

Checks to run:
- [x] Every term is defined or obvious
- [ ] No two items in scope contradict each other (blocked on Conflict #1: `<= 15%` target vs `t = 0` physical floor)
- [ ] No scope item contradicts a constraint or the stack (blocked on Conflict #1 and #3)
- [x] Every success criterion is measurable
- [x] Every in-scope item is covered by a success criterion
- [x] Nothing is both in and out of scope
- [x] One choice per stack layer
- [x] README and other docs agree with this brief
- [ ] The user has explicitly approved locking (awaiting James via `CHAT.md` `M-0002`)

## 9. Version history

| Version | Date | Change | Approved by |
| --- | --- | --- | --- |
| 0 | 2026-12-12 | Initial comprehensive DRAFT populated with verified research and Conflict Check #1-#4 | pending human lock |
