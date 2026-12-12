# PLAN

Project plan. Derived only from `PROJECT_BRIEF.md`. The board pulls its cards from here. If the plan needs something the brief does not cover, raise a change request in `BRIEF_CHANGES.md`. Do not invent scope here.

**Rules**
- Each milestone has a goal, scope, and exit criteria that can be checked yes or no.
- Every milestone traces to at least one success criterion in the brief.
- Work milestones in order unless the user says otherwise. Do not start M(n+1) work while M(n) exit criteria are unmet.
- Change the plan freely (it is not locked), but log a LEDGER entry and update the board when you do.
- When a milestone's exit criteria are all ticked, mark it Done with the date.

**Brief version this plan is based on:** 0 (DRAFT, pending human conflict resolution and lock in `CHAT.md` `M-0002`)

## Milestone template (copy for each new milestone)

```
## M<n>: name
- Status: Not started | Active | Done (YYYY-MM-DD)
- Goal: one sentence
- Brief criteria covered: which success criteria
- Scope: bullets
- Exit criteria:
  - [ ] checkable condition
- Risks and dependencies: bullets
```

## M0: Foundation
- Status: Active (repo tooling & docs ready; brief lock and `main` merge pending human review)
- Goal: Repo hygiene, CI, baseline audit, and framework documentation are ready so product packaging and decision-making are grounded in verified evidence.
- Brief criteria covered: SC-6 (setup), SC-3 (baseline bug audit)
- Scope:
  - Line-by-line audit of `sprout-post-predictor-only.ts` (all 9 code bugs + 7 modeling flaws)
  - Audit of live Dec 2026 `xai-org/x-algorithm` mechanics and public X endpoint economics
  - Repo infrastructure (`.gitignore`, `.env.example`, `.github/workflows/ci.yml`, `README.md`) and agent framework docs (`PROJECT_BRIEF.md`, `PLAN.md`, `BOARD.md`, `CHECKLIST.md`, `DECISIONS.md`, `CHAT.md`, `CONVERSATIONS.md`, `LEDGER.md`, `HANDOFF.md`)
- Exit criteria:
  - [x] Baseline audit, X algorithm audit, and decision-theoretic math analysis completed and verified
  - [x] `.gitignore`, `.env.example`, CI workflow (`ci.yml`), and `README.md` configured
  - [ ] `PROJECT_BRIEF.md` Conflict Check #1-#4 resolved with James and locked (`Status: LOCKED`, Version 1)
  - [ ] CI green on `main` after PR merge
- Risks and dependencies:
  - Brief lock depends on James resolving Conflict #1-#4 (`CHAT.md` `M-0002`).

## M1: Real X Data & Leak-Free Benchmark Harness
- Status: Done (2026-12-12)
- Goal: Assemble verified real `<20k`-follower X datasets, measure the model-free identical-twin physical floor, and certify a leak-free 5-fold GroupKFold + 48-hour settlement-gap evaluation harness with 4 mandatory baselines.
- Brief criteria covered: SC-1 (physical floor audit), SC-2 (baseline ratios), SC-5 (zero-leak canaries)
- Scope:
  - Download and verify real X datasets (`usc_x24_oct_nov2024`, `friends_as_sensors_random_2023_2025`, `avp_tweets`, plus 30-day unbroken `usc_x24_sep17_oct16_2024_continuous`)
  - Normalize into 5 canonical benchmarks (`usc_orig`, `usc_all`, `fas_2024_orig`, `fas_2024_all`, `avp_tech`) + 14-day Bounty-Mirror holdouts
  - Port `sprout-post-predictor-only.ts` bit-for-bit to Python (`0 / 1,025` mismatches vs Node v22)
  - Implement and certify `5/5` automated zero-leak canaries and measure the model-free identical-twin aleatoric floor (`24.91%-33.33%`)
- Exit criteria:
  - [x] All 5 canonical real-X benchmarks normalized and verified (zero synthetic targets)
  - [x] Bit-for-bit Sprout TS-to-Python parity verified (`0 / 1,025` mismatches)
  - [x] `5/5` automated zero-leak canaries passed on `usc`, `fas_2024`, and `avp_tech` (`0.0` mutation diff)
  - [x] All 4 mandatory baselines (`recent_mean`, `recent_median`, `sprout_ts_port`, `bayes_opt_constant`/`bayes_opt_eb`) scored with 95% cluster CIs
  - [x] Model-free identical-twin aleatoric floor (`24.91%-33.33%`) and variance decomposition verified
- Risks and dependencies:
  - None (completed).

## M2: Multi-Family Distributional Modeling & Super-Ensemble
- Status: Done (2026-12-12)
- Goal: Engineer strictly causal `t = 0` tabular, X-algorithm, FWL-centered, NLP, and Wave 4 forensic features; train 11 diverse distributional models across 5 model families; and fuse them via nested-OOF CDF probability-space pooling (`LOP-CDF` / `Hybrid-LOP-LGBM`).
- Brief criteria covered: SC-1, SC-2, SC-3, SC-4, SC-5
- Scope:
  - Strict `t = 0` feature pipeline (48h settlement gap, Snowflake reply speed, FWL causal centering, TF-IDF + Potion-256d + MiniLM + BGE-small + SAR-kNN + Contrastive-Flop MLP, W4-A time-decayed format-matched anchors, W4-B CUSUM changepoints)
  - 11 diverse models across 5 families (`G1-G3` LightGBM dist, `C1-C3` Copula/TTA, `X1-X2` CatBoost/XGBoost, `N1-N2` Deep Neural ResMLP/Set-Attention, `S1` Wave 4 Forensic Regime Specialist)
  - Strictly nested 5-fold GroupKFold Super-Ensemble (`LOP-CDF`, `Hybrid-LOP-LGBM`) + Pareto Tier analysis (`Tier A3/B2/C3`) + 30-day continuous temporal holdout
- Exit criteria:
  - [x] All 11 models beat `W2 Best Bayes-Opt` across all 5 canonical benchmarks with positive within-account Spearman
  - [x] Nested-OOF 11-model Super-Ensemble achieves 5/5 all-time records (`41.33%` `usc_orig`, `33.37%` 14d Mirror = `47.99x`, `47.50%` `usc_all`, `49.67%` `fas_2024_orig`, `52.37%` `fas_2024_all`, `44.61%` / Tier B2 `44.52%` `avp_tech`)
  - [x] Exact Sprout Bayes calibration verified (`P_w(Y > y_hat) = 49.1%-50.1%`, target `50.0%`)
  - [x] True 30-day continuous temporal holdout (`Sep 17-30` -> `Oct 3-16`, 265 unseen accounts) verified (`40.23%` orig, `44.62%` all)
  - [x] Pareto Tier B2 latency verified `<80 ms` (`~55 ms` p50) and compute cost `<$0.0001/post`
- Risks and dependencies:
  - Physical floor (`24.9%-33.3%`) prevents hitting raw linear `<= 15%` at `t = 0`; escalated cleanly to M3.

## M3: Production Packaging & Bounty Resolution
- Status: Active
- Goal: Package the verified Python distributional predictor and upgraded zero-dependency TypeScript v2 drop-in cleanly into this repo with full CI, deliver the executive benchmark report, and resolve the bounty target conflict with James and Declan.
- Brief criteria covered: SC-1, SC-3, SC-4, SC-5, SC-6
- Scope:
  - Clean Python package (`pyproject.toml`, `src/x_view_predictor/`, FastAPI + CLI, `scripts/train_production.py`, `tests/`)
  - Upgraded zero-dependency TypeScript v2 module (`ts/sprout-predictor-v2.ts`), archived legacy baseline (`ts/sprout-post-predictor-legacy.ts`), and Node v22 test suite (`ts/test-sprout-v2.mjs`)
  - Publication-grade executive & technical report (`docs/BENCHMARK_REPORT.md`) with 3 concrete strategic options
  - Human review of `PROJECT_BRIEF.md` Conflict Check #1-#4 (`CHAT.md` `M-0002`) and final bounty/integration decision
- Exit criteria:
  - [x] `ts/sprout-predictor-v2.ts` fixes all 9 audited legacy bugs, ports Wave 1-4 breakthroughs, and passes `node ts/test-sprout-v2.mjs` 100%
  - [x] `docs/BENCHMARK_REPORT.md` synthesizes all verified Waves 1-4 numbers and 3 strategic options for James and Declan
  - [ ] Python package (`ruff check src tests`, `pytest -v`, `scripts/train_production.py --verify`) verified green on branch
  - [ ] PR opened on `feat/post-view-predictor` with `ci` and `agent-docs-check` passing
  - [ ] James resolves `CHAT.md` `M-0002` (Conflict Check #1-#4, brief lock approval, and bounty negotiation vs `+1h/+6h` cascade mode vs Sprout Tier B2 deployment)
- Risks and dependencies:
  - Final bounty submission is blocked until James decides how to handle Conflict #1 (`<= 15%` raw MAPE vs proven `24.9%-33.3%` physical floor).
