# DECISIONS

Lightweight decision log (ADR style). Add an entry when you choose a library, pattern, schema, or approach that someone could reasonably question later. Newest at the bottom. Do not rewrite old entries: supersede them with a new one.

A decision may never contradict the locked `PROJECT_BRIEF.md`. If it needs to, raise a change request in `BRIEF_CHANGES.md` instead.

## Template

```
### D-NNN: short title
- Date: YYYY-MM-DD
- Status: Proposed | Accepted | Superseded by D-NNN
- Decided by: agent or human name
- Context: what forced a choice
- Decision: what we chose
- Why: the reasons
- Alternatives rejected: and why
- Consequences: what gets easier, what gets harder, what to revisit
```

## Log

### D-001: Use the agent framework docs for session continuity
- Date: 2026-12-05
- Status: Accepted
- Decided by: James Camarota
- Context: AI agents lose context between sessions.
- Decision: Keep state in repo docs (HANDOFF, LEDGER, BOARD, CHECKLIST, PLAN) and a locked PROJECT_BRIEF.
- Why: Docs in git survive any tool or session. Locking the brief prevents drift.
- Alternatives rejected: relying on chat history or tool memory.
- Consequences: every session must update the docs. CI enforces it.

### D-002: Exact 1/max(Y, 10) Bayes decoding and MM-majorized log-space GBDT objective
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Waves 1-4)
- Context: Sprout's evaluation metric `relativeError = |pred - y| / max(y, 10)` penalizes overprediction unboundedly while capping underprediction below 100%. Standard Log-MAE / Log-MSE predicts the conditional median (`+15` to `+30 pp` worse SRE), LightGBM's built-in `mape` hardcodes `1/max(|y|, 1)` (over-shrinking micro-accounts by 2x), and naive second-order log-space MAPE Hessians are concave under underprediction (verified `2,806.5%` blowup).
- Decision: Predict full conditional distributions on the canonical `TAU_21` quantile grid and decode via the exact `1 / max(Y, 10)` weighted median (`weighted_median_sprout`), paired with a positive-definite Majorization-Minimization Hessian bound `h_MM(z) = max(w * exp(z), 0.25 * w * y, 1e-2)` for direct log-space GBDT training.
- Why: Achieves exact Bayes optimality out of the box (verified weighted exceedance `P_w(Y > y_hat) = 49.1%-50.1%` across all 5 real X benchmarks, target `50.0%`), eliminates gradient explosions, and preserves both `views_48h` (SRE-optimal) and `views_48h_median` (`q50`, optimal for `sMAPE`/`WAPE`/`logMAE`).
- Alternatives rejected: Fixed `HISTORY_BIAS = 0.9` multiplier (ignores heteroscedastic account dispersion), LightGBM `objective='mape'` (wrong denominator floor `1` instead of `10`), and post-hoc 3-parameter shift calibration (rejected out-of-fold on 4/5 benchmarks).
- Consequences: Point estimates `views_48h` intentionally sit below the median (`P(Y > y_hat) ~ 65%-73%`) as mathematically required by MAPE; callers wanting a 50/50 median should read `views_48h_median` (`p50`).

### D-003: Strict 48-hour settlement gap and automated 5-test zero-leak canary suite
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Waves 1-4)
- Context: When locking in a pre-publication prediction at time `t_i`, prior posts published inside `(t_i - 48h, t_i)` have NOT yet finished accumulating their 48-hour views, yet their timestamps and text ARE known and drive X's 48-hour Author Diversity decay (`0.75 * 0.5^k + 0.25`). Naive chronological splits leak unsettled views.
- Decision: Hard-mask `views`, `likes`, `reposts`, `replies`, `quotes`, and `bookmarks` to `None` for all historical posts with `t_j > t_i - 48h` while retaining timestamps, post types, and text for cadence/burst features, enforced in both Python and TypeScript and verified by 5 automated zero-leak canaries (`disjoint_accounts`, `follower_cap`, `draft_isolation`, `future_mutation = 0.0`, `48h_settlement_gap = 0.0`).
- Why: Guarantees offline CV matches real live judging conditions with zero optimistic leakage.
- Alternatives rejected: Using all `t_j < t_i` views (leaks future 48h outcomes of recent posts) or dropping `(t_i - 48h, t_i)` completely (blinds the model to 5-minute bursts and 48h Author Diversity).
- Consequences: Slightly reduces settled history depth on short windows, but eliminates a major real-world train/serve skew bug.

### D-004: Frisch-Waugh-Lovell (FWL) causal account-relative centering and Wave 4 forensic features (W4-A/B/C)
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Waves 2-4)
- Context: Global models conflate between-account style differences with within-account post quality, while unweighted 30-post windows suffer severe inertia on promo cutoffs (`@topnewsbycpac`) and bimodal external-link vs native publishers (`31%-51%` of top-200 worst misses).
- Decision: Center `t = 0` features causally against each account's own prior feature mean (`x - causal_past_mean_u(x)`, zero target labels), add exponentially time-decayed `1/max(y, 10)` weighted medians (`HL = 3d, 7d, 14d, 30d`), format-matched (`has_external_link`, `has_media`) causal history, CUSUM regime-shift detectors, zero-API Snowflake reply speed, draft-to-author-bio cosine, and a nonlinear Contrastive-Flop MLP.
- Why: FWL centering nearly doubled within-account `R^2` across text, length, and mention features (`TF-IDF` within-account `R^2` rose `6.04% -> 9.80%` strictly causal); Wave 4 forensic features drove Model `S1` to 3/5 single-model records, 4/4 14-day Bounty-Mirror records, and `-1.33 pp` improvement on the double-disjoint 30-day continuous temporal holdout (`40.23%`).
- Alternatives rejected: Uncentered global features only, unweighted 30-post history windows, and hardcoding X's theoretical `0.75 * 0.5^k + 0.25` decay formula instead of letting models learn empirical burst/cadence curves.
- Consequences: Slightly richer causal state computation, mitigated via compact C/NumPy vectorization (`20.61 ms` p50 live latency, `0.0` batch-vs-single parity).

### D-005: 5-family LOP-CDF probability-space pooling and Hybrid-LOP-LGBM ensembling
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Wave 4)
- Context: Averaging point predictions across diverse models ignores cross-model epistemic disagreement and systematically overpredicts under asymmetric MAPE (Theorem 3), while unconstrained Level-2 GBDT stackers can extrapolate outside the base hull on extreme regime-shift outliers (e.g., `usc_orig` Fold 1 `@topnewsbycpac`).
- Decision: Pool diverse model families (`gbdt_dist`, `catboost_xgb`, `copula_tta`, `deep_neural`, `forensic_booster`) in CDF probability space (`LOP-CDF`) on the shared `TAU_21` grid and decode ONCE via exact `1 / max(Y, 10)` weighted median; optionally blend 50/50 with depth-3 `Meta-LGBM-MM` (`Hybrid-LOP-LGBM`) for max accuracy.
- Why: `LOP-CDF` beats simplex-optimized point averaging across all 5 benchmarks (peaking at `-0.44` to `-0.55 pp` on OOD `avp_tech`), stays strictly inside the convex hull of base distributions, and `Hybrid-LOP-LGBM` ranks #1 overall across all 5 canonical benchmarks.
- Alternatives rejected: Simple point averaging (ignores epistemic variance), pure Level-2 tree stacking without convex-hull guard (vulnerable to Fold 1 outlier extrapolation), and Regime-LOP weight splitting (higher variance on smaller datasets).
- Consequences: Every model family must emit calibrated `TAU_21` quantiles, which also provides free `p10`-`p90` uncertainty intervals and `cov80 ~ 82%-85%`.

### D-006: Production Pareto Tier B2 Python service plus zero-dependency TypeScript v2 fallback
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Waves 4-5)
- Context: The full 11-model ensemble requires ~85 ms and all 11 model artifacts, whereas Sprout's existing codebase is zero-dependency TypeScript (`sprout-post-predictor-only.ts`) and Declan's live judging format (Python service vs standalone TS) is still open (Conflict #4).
- Decision: Ship (1) a compact Python package + FastAPI/CLI (`src/x_view_predictor/`) targeting the Tier B2 Pareto sweet spot (`~55 ms` p50, `<$0.0001/post`, within `+0.04 pp` of the full 11-model ensemble and setting a `44.52%` OOD `avp_tech` record), with pure-NumPy neural inference to avoid PyTorch runtime startup overhead; and (2) a zero-dependency Node 22 native TypeScript v2 drop-in (`ts/sprout-predictor-v2.ts`) that fixes all 9 legacy bugs, cuts real `usc_orig` error `5.52x` vs legacy (`287.04% -> 51.96%` in `0.083 ms` p50), and calls the Python `/predict` API via `scorePostRemote()` with automatic local fallback.
- Why: Covers both runtime delivery options with zero paid LLM dependencies and guarantees resilient zero-downtime fallback inside Sprout.
- Alternatives rejected: Paid LLM-in-the-loop scoring (slower, higher cost, worse than fine-tuned encoders in published X benchmarks) and shipping only Python without a drop-in TypeScript upgrade.
- Consequences: Two implementations must keep the canonical `PredictionRequest` / `PredictionResponse` JSON contract synchronized (verified in CI via `ci.yml`).

### D-007: Honest disclosure of proven 24.9%-33.3% physical floor and keeping PROJECT_BRIEF.md in DRAFT
- Date: 2026-12-12
- Status: Accepted
- Decided by: Antigravity swarm (Waves 2-5)
- Context: Three independent proofs (model-free real-X identical twins `24.91%-33.33%`, `0 / 3,948` random `<20k` accounts under the analytical `sigma <= 0.189` ceiling, and X's live `author_cold_start.rs` Thompson Sampling + `1fav`/`32fav` cascade gates) prove that `<= 15%` raw linear MAPE at `t = 0` is physically unreachable on unrestricted `<20k` X accounts.
- Decision: Do NOT fabricate claims, overfit, cherry-pick, or self-lock `PROJECT_BRIEF.md`. Keep `PROJECT_BRIEF.md` at `Status: DRAFT` (Version 0), document Conflicts #1-#4 in Section 8, publish the full evidence and 3 strategic options in `docs/BENCHMARK_REPORT.md`, and flag `M-0002` to `@james` in `CHAT.md` and `T-008` in `BOARD.md`.
- Why: Obeys `RULES.md` Rules 3, 17, 28, and 30 ("Report plainly", "Never lock the brief yourself") and gives James verified mathematical ammunition to negotiate with Declan or pivot to `+1h/+6h` early-cascade mode or direct Sprout integration.
- Alternatives rejected: Silently ignoring the contradiction, self-locking the brief, or presenting `log1pMAPE` (`9.19%-10.30%`) as if it were raw linear MAPE.
- Consequences: Final bounty submission and brief lock wait on James's reply to `CHAT.md` `M-0002`.
