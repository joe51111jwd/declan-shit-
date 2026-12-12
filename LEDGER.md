# LEDGER

Append-only session log. This is the project's memory.

**Rules**
- Add a new entry at the **bottom** at the end of every session. Newest last.
- Never edit, reorder, or delete an old entry. If an old entry was wrong, add a new entry that corrects it and references the old one by number.
- One entry per session. Be specific: file paths, command names, error messages. No vague summaries.
- Never put secrets or real personal data here.

## Entry template (copy this, do not edit this block)

```
### Entry NNN
- Date: YYYY-MM-DD HH:MM TZ
- Agent: tool and name (for example "Claude Code", "Cursor agent", "Codex")
- Goal: one line, plus board card IDs
- What changed:
  - path/to/file: what and why
- Decisions (and why):
  - decision, reason, alternatives rejected (also add to DECISIONS.md if lasting)
- Problems:
  - what went wrong, what you tried, current state (or "none")
- Brief conflicts or change requests: none, or reference to BRIEF_CHANGES.md item
- Next step: the single most useful thing the next session should do
```

## Entries

### Entry 001
- Date: <!-- FILL -->
- Agent: <!-- FILL -->
- Goal: Bootstrap agent framework
- What changed:
  - Framework docs added (AGENTS.md, HANDOFF.md, LEDGER.md, CHECKLIST.md, RULES.md, BOARD.md, PLAN.md, PROJECT_BRIEF.md, DECISIONS.md, BRIEF_CHANGES.md, CHAT.md).
- Decisions (and why):
  - none yet
- Problems:
  - none
- Brief conflicts or change requests: none
- Next step: run the first-run bootstrap in AGENTS.md and lock the brief with the user.

### Entry 002
- Date: 2026-12-12 13:20 America/New_York
- Agent: Antigravity swarm (`prod-ts-and-docs`, Waves 1-5)
- Goal: Deliver upgraded zero-dependency TypeScript v2 module, verified Wave 1-4 benchmark report, CI workflow, README, and complete agent framework docs (`T-001..T-005`, `T-007`, blocking `T-008`)
- What changed:
  - `ts/sprout-post-predictor-legacy.ts`: archived unmodified legacy `sprout-post-predictor-only.ts` baseline for parity checks and rollback.
  - `ts/sprout-predictor-v2.ts`: implemented zero-dependency Node 22 TypeScript v2 predictor fixing all 9 audited legacy bugs, porting native 48h scaling (`24h=0.89x`, `7d=1.04x`), strict 48h settlement gap, exponentially time-decayed (`HL=14d`) `1/max(y,10)` Empirical Bayes anchors, asymmetric left/right semivariance, real-X flop cliffs (self-thread, leading `@` vs `.@`, 5m burst, lang mismatch, `PROMOTES_*` bait, reply Snowflake speed + `isBlue x parentFollowers`), and `scorePostRemote()` with graceful local fallback.
  - `ts/test-sprout-v2.mjs`: added 19-test Node 22 verification suite (`node ts/test-sprout-v2.mjs`: `19 passed, 0 failed`) plus verified real `usc_orig` lift (`51.96%` vs legacy `287.04%` = `5.52x`, `41.22%` 14d mirror, `83.89%` vs `822.85%` cold-start `0..4` = `9.81x`, `0.083 ms` p50).
  - `docs/BENCHMARK_REPORT.md`: published complete verified Wave 1-4 progression, multi-metric transparent tables (`SRE`, `Raw MAPE`, `MedAPE`, `WAPE`, `sMAPE`, `log1pMAPE`, `within2x`, `spearman_u`, `cov80`), 3 independent proofs of the `24.9%-33.3%` physical floor at `t = 0`, Pareto Tier B2 analysis, and 3 strategic options for James and Declan.
  - `.github/workflows/ci.yml`, `.gitignore`, `.env.example`, `README.md`: added Python (`ruff` + `pytest`) + Node 22 (`node ts/test-sprout-v2.mjs`) CI workflow, ML artifact ignore rules, env var names without secrets, and full usage guide.
  - `PROJECT_BRIEF.md`, `PLAN.md`, `BOARD.md`, `CHECKLIST.md`, `DECISIONS.md`, `CHAT.md`, `CONVERSATIONS.md`, `docs/conversations/2026-12-12-antigravity-post-view-predictor-bounty.md`, `HANDOFF.md`: populated `PROJECT_BRIEF.md` as `Status: DRAFT` (Version 0) with Conflict Check #1-#4, added ADRs `D-002..D-007`, resolved `CHAT.md` `M-0001` and logged blocker `M-0002` to `@james`, recorded James's verbatim session conversation, updated board cards `T-001..T-011`, and rewrote `HANDOFF.md`.
- Decisions (and why):
  - Kept `PROJECT_BRIEF.md` in `Status: DRAFT` and escalated Conflict #1-#4 via `CHAT.md` `M-0002` and `BOARD.md` `T-008` (Rules 3, 28, 30); logged ADRs `D-002..D-007` in `DECISIONS.md`.
  - Fixed `1/y` prior-dominance in TS v2 Empirical Bayes by blending `log(prior)` and `log(tdWmed10)` smoothly in log space and calibrating prior semivariance (`sigmaL=0.72, sigmaR=1.00`) to verified random-X medians (`0.748 / 1.034`).
- Problems:
  - Proven `24.91%-33.33%` real-X identical-twin physical floor conflicts directly with raw linear `<= 15%` average miss at `t = 0`. Documented honestly with 3 concrete options rather than gaming or cherry-picking.
- Brief conflicts or change requests: `PROJECT_BRIEF.md` is still `DRAFT` (Version 0); open Conflict Check items #1-#4 tracked in Section 8, `CHAT.md` `M-0002`, and `BOARD.md` `T-008`.
- Next step: Finish Python package verification (`T-006`), open PR from `feat/post-view-predictor` (`T-011`), and get James's reply on `CHAT.md` `M-0002` to resolve Conflict #1-#4 and lock `PROJECT_BRIEF.md`.

### Entry 003
- Date: 2026-12-12 14:25 America/New_York
- Agent: Antigravity swarm (`coordinator` + `prod-python-builder`, Wave 5 integration)
- Goal: Complete production Python package `src/x_view_predictor/`, verify all tests/lint/canaries/live bundle, and prepare PR (`T-006`, `T-011`)
- What changed:
  - `pyproject.toml`, `src/x_view_predictor/` (`schemas.py`, `math_decoder.py`, `sprout_baseline.py`, `features.py`, `_regime_features.py`, `nlp.py`, `enricher.py`, `models.py`, `_tree_models.py`, `_copula_tta.py`, `_neural_dist.py`, `api.py`, `cli.py`): shipped self-contained 4-family distributional `PostViewPredictor` (`LGBM-MM`, `LGBM-AsymFlop`, `XGB-MMAsym`, `CopulaTTA`, pure-NumPy exported `NeuralResMLPDist` with zero `torch` at serving time) pooled via exact `LOP-CDF` + `1/max(Y,10)` Bayes decoding, FastAPI endpoints, CLI, and optional `FXTwitterEnricher` + `TwitterAPIIOClient`.
  - `scripts/train_production.py` & `tests/` (`test_math_decoder.py`, `test_sprout_parity.py`, `test_features_and_canaries.py`, `test_predictor_e2e.py`): verified `ruff check src tests scripts/train_production.py` (`0` errors), `pytest -v` (`18 passed in 13.70s`), `node ts/test-sprout-v2.mjs` (`19 passed, 0 failed`), `5/5` official zero-leak canaries (`future_diff=0.0`, `settlement_gap_diff=0.0`), `3.39 MB` serialized bundle (`45.97 ms` p50 warm, `roundtrip_max_diff=0.0`), and standalone 5-fold GroupKFold OOF (`usc_orig` `42.06%` Nested-LOP / `15.69x` vs `recent_mean` / `sp_u=+0.3245`; OOD `avp_tech` `44.82%` / `4.51x` / `log1pMAPE=10.30%`).
  - `BOARD.md`, `CHECKLIST.md`, `HANDOFF.md`, `docs/conversations/2026-12-12-antigravity-post-view-predictor-bounty.md`: marked `T-006` Done with verified evidence.
- Decisions (and why):
  - Exported the PyTorch `NeuralResMLPDist` weights to `.npz` (`0.59 MB`) for pure-NumPy inference so live serving stays `<50 ms` p50 with zero `torch` startup memory or runtime dependency.
  - Kept trained binary bundle under gitignored `artifacts/production_bundle/` (`3.39 MB`) with deterministic reproduction via `scripts/train_production.py --verify`.
- Problems:
  - None in code/tests/CI; physical `24.9%-33.3%` aleatoric floor conflict remains openly documented in `PROJECT_BRIEF.md` Section 8, `CHAT.md` `M-0002`, and `BOARD.md` `T-008`.
- Brief conflicts or change requests: `PROJECT_BRIEF.md` stays `Status: DRAFT` (Version 0) pending James's decision on Conflict Check #1-#4 (`CHAT.md` `M-0002`).
- Next step: Push `feat/post-view-predictor`, open PR to `main` (`T-011`), confirm CI + `agent-docs-check` pass, and await James's response to `M-0002`.
