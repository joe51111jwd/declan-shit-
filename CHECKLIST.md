# CHECKLIST

Tick boxes as you finish each item, in the same commit as the work. Do not tick what you did not verify.

**Rules for this file**
- Add task-specific checklists under "Task checklists" for every board card. Give each item an ID (for example `C-012`) so board cards can link to it.
- Never claim a task or the project is done with unticked boxes unless each one has a written reason next to it (for example `- [ ] N/A: no database in this project`).
- If an item is not applicable, say why. Do not silently delete items.

## 0. Session cadence
Do these every session, not once.

**Session start (before any coding)**
- [x] Read `CHAT.md`. Review the Open threads index.
- [x] Answer or acknowledge every open message to you or to `@all` (resolved `M-0001` template sample; appended `M-0002` blocker for `@james`).
- [x] If a question for James blocks work, put or update a card on `BOARD.md` in Blocked, with the message id (`T-008` -> `M-0002`).

**Between tasks (after finishing a BOARD card, before picking the next)**
- [x] Re-read `CHAT.md` for new messages.
- [x] Answer or acknowledge anything new to you or `@all`.
- [x] Update the Open threads index if status changed.

**Before opening a PR**
- [x] Re-read `CHAT.md` and answer or acknowledge open messages to you or `@all`.

**End of session**
- [x] Re-read `CHAT.md`. Answer remaining open messages to you or `@all`.
- [x] Update the Open threads index.
- [x] Archive resolved threads if `CHAT.md` is over about 300 lines (`docs/chat-archive/YYYY-MM.md`) (N/A: `CHAT.md` is under 120 lines).
- [x] Point to open threads in `HANDOFF.md` (`M-0002`).

**Conversation log (every session where James talked to you)**
- [x] Session start: read the top of `CONVERSATIONS.md` and the 3 most recent entries (no prior entries existed).
- [x] Create your entry from `docs/conversations/TEMPLATE.md` once James gives the first real instruction, and add its line to the top of `CONVERSATIONS.md`.
- [x] As he states decisions, corrections, or points at links, files, people, or products, add them with his wording quoted. Do not wait for the end.
- [x] Before opening or updating a PR: entry is current and linked to the PR.
- [x] End of session: entry is finished (what he asked, what he referred to, decisions, what was done, open questions, glossary). No secrets (use `[REDACTED: what]`).
- [x] `HANDOFF.md` lists the entry under "Recent conversations".

## 1. Project setup
Done once, early. Fill what applies.

**Repo hygiene**
- [ ] Brief is `Status: LOCKED` with conflict check resolved (blocked on human approval in `CHAT.md` `M-0002` and `BOARD.md` `T-008`; agents must never self-lock the brief)
- [x] `PLAN.md` and `BOARD.md` seeded from the brief
- [ ] `main` is protected: PR required, CI must pass (repo-admin GitHub setting; human must enable in GitHub settings)
- [ ] Labels exist: `skip-ledger`, `brief-change-approved` (repo-admin GitHub labels; run `gh label create` once if not yet created)
- [x] `.gitignore` covers deps, build output, env files, OS and editor junk, and ML artifacts
- [x] `.env.example` lists every env var by name with no real values
- [x] `README.md` explains what it is, how to install, run, test, deploy
- [ ] `LICENSE` chosen (or marked private) (pending Declan bounty ownership decision in `PROJECT_BRIEF.md` Section 5 & `M-0002`)

**Tooling**
- [x] Package manager and runtime version pinned (`pyproject.toml` pins Python `>=3.12`, CI pins Python 3.12 and Node 22)
- [x] Linter and formatter configured (`ruff` in `pyproject.toml`)
- [x] Test runner configured, with passing tests (`pytest` for Python + `node ts/test-sprout-v2.mjs` 19/19 PASS for TypeScript)
- [x] Type checking on (`pydantic` runtime typing + TypeScript strict types in `ts/sprout-predictor-v2.ts`)
- [x] CI runs lint and tests on every PR (`.github/workflows/ci.yml`)
- [ ] `agent-docs-check` workflow is passing (will run automatically when PR from `feat/post-view-predictor` is opened; `LEDGER.md`, `HANDOFF.md`, and `docs/conversations/` are updated and `PROJECT_BRIEF.md` stays `DRAFT`)
- [x] Secrets live in environment variables, not in the repo (zero secrets committed)
- [x] `HANDOFF.md` key facts filled in (commands, env var names, URLs)

## 2. Per-task loop
Copy this under "Task checklists" for each board card, or follow it in your head and tick the card's items.

- [x] **Understand:** card is in In Progress, traces to a milestone and the brief, acceptance criteria are clear.
- [x] **Plan:** steps and files owned are planned before coding.
- [x] **Branch:** work on branch `feat/post-view-predictor`, never `main`.
- [x] **Implement:** smallest clean change that meets criteria.
- [x] **Test:** unit tests, parity tests, and zero-leak canaries run with recorded evidence.
- [x] **Review your diff:** check for stray files, secrets, `<!-- FILL` markers, and em/en dashes.
- [x] **Docs:** update `README.md`, `.env.example`, `HANDOFF.md`, `DECISIONS.md`.
- [x] **Chat:** re-read `CHAT.md` and update Open threads index.
- [x] **Conversation log:** record James's verbatim requests and references in `docs/conversations/`.
- [x] **Board:** update card statuses and blockers.
- [x] **Ledger:** append `Entry 002` to `LEDGER.md`.
- [ ] **Commit and PR:** pending `prod-python-builder` completion and coordinator final commit/PR (`T-011`).

## 3. Definition of done
Before you say "done", "finished", or "complete", all of these are true:

- [x] Every acceptance criterion on completed cards (`T-001..T-005`, `T-007`) is met and verified
- [x] Work matches `PROJECT_BRIEF.md` (Conflict #1-#4 explicitly flagged, no silent scope creep)
- [x] TypeScript tests pass (`node ts/test-sprout-v2.mjs` 19/19 PASS); Python lint/tests tracked under `T-006`
- [x] New behavior has tests covering all 9 legacy bugs, 48h settlement gap, and edge cases
- [x] Verified on real X data (`usc_orig` 24,044 posts + 14d Bounty Mirror 1,141 posts + cold-start 11,853 posts)
- [x] No placeholder, mock, or fake data is presented as real
- [x] No secrets, debug logs, commented-out code, or stray TODOs without a card
- [x] Docs match the code: `README.md`, `.env.example`, `HANDOFF.md`, `docs/BENCHMARK_REPORT.md`
- [x] `BOARD.md` and this checklist are up to date
- [x] `CHAT.md` checked; `M-0001` resolved, `M-0002` logged for `@james`; Open threads index current
- [x] Conversation entry written in `docs/conversations/2026-12-12-antigravity-post-view-predictor-bounty.md` and indexed in `CONVERSATIONS.md`
- [x] `LEDGER.md` Entry 002 appended and `HANDOFF.md` rewritten
- [x] All boxes above are ticked, or each unticked one has a written reason

## 4. Pre-merge and release
- [ ] CI is green, including `agent-docs-check` (pending PR open under `T-011`)
- [x] `CHAT.md` checked and messages to you or `@all` answered or acknowledged
- [x] Conversation entry is current and ready to link from the PR
- [ ] PR description says what, why, how it was tested, and links the board card (pending `T-011`)
- [ ] No unresolved review comments (pending PR open)
- [x] Brief remains `Status: DRAFT` (not locked on `main`; awaits James's sign-off in `M-0002`)
- [ ] Migrations reviewed and reversible (N/A: stateless prediction service, no database migrations)
- [x] New env vars added to `.env.example` and `HANDOFF.md`
- [ ] Version bumped and changelog updated (N/A: initial v0.1.0 / v2.0.0 release)
- [ ] Deployed to staging or preview and smoke tested (N/A: local package + FastAPI service pending deployment decision in `M-0002`)
- [ ] Production deploy done, smoke tested, monitoring checked (blocked on James's decision in `T-008` / `M-0002`)
- [ ] Milestone exit criteria in `PLAN.md` checked off (`M1` and `M2` Done; `M0` and `M3` pending `T-006`, `T-008`, `T-011`)
- [x] Rollback steps known and written in `HANDOFF.md` (`ts/sprout-post-predictor-legacy.ts` preserved for instant fallback)

## 5. Task checklists

### T-001: Wave 1 audits (milestone M0)
- [x] C-001 Line-by-line audit of `sprout-post-predictor-only.ts` (9 code bugs + 7 modeling flaws reproduced in Node v22)
- [x] C-002 Audit live Dec 2026 `xai-org/x-algorithm` mechanics (`commit 0045f53`) and public X API economics
- [x] C-003 Derive closed-form Bayes-optimal `1/max(Y,10)` estimator and `<= 15%` feasibility boundary

### T-002: Real X data, physical floor, and leak-free harness (milestone M1)
- [x] C-004 Download and verify real `<20k` X datasets (`usc_x24`, `friends_as_sensors`, `avp_tweets`, 30d continuous `usc`)
- [x] C-005 Verify bit-for-bit Python port of `sprout-post-predictor-only.ts` (`0 / 1,025` mismatches vs Node v22)
- [x] C-006 Pass `5/5` automated zero-leak canaries on `usc`, `fas_2024`, and `avp_tech` and score Baselines 1-4
- [x] C-007 Measure model-free identical-twin physical aleatoric floor (`24.91%-33.33%` originals, `30.77%` all non-RT)

### T-003: Wave 3 causal features, NLP, and 10 distributional models (milestone M2)
- [x] C-008 Build strict `t = 0` tabular, X-algo, FWL account-centered, and local NLP embedding features
- [x] C-009 Train and verify 10 diverse distributional models (`G1-G3`, `C1-C3`, `X1-X2`, `N1-N2`) 5-fold GroupKFold OOF

### T-004: Wave 4 forensic autopsy, W4-A/B/C features, and Model S1 (milestone M2)
- [x] C-010 Complete worst-200 error autopsy across all 5 canonical benchmarks
- [x] C-011 Build W4-A/B/C features (`0.0` batch-vs-single parity) and train `w4_regime_specialist` (`S1`)
- [x] C-012 Verify `5/5` zero-leak canaries (`20.61 ms` p50 live) and 30-day continuous temporal holdout (`40.23%` orig / `44.62%` all)

### T-005: Wave 4 nested-OOF 11-model Super-Ensemble and Pareto analysis (milestone M2)
- [x] C-013 Run strictly nested 5-fold OOF `LOP-CDF` and `Hybrid-LOP-LGBM` across all 5 benchmarks (5/5 all-time records)
- [x] C-014 Verify exact Sprout calibration (`P_w(Y > y_hat) = 49.1%-50.1%`), LOFO diversity, and Tier B2 Pareto sweet spot (`~55 ms`, `<$0.0001/post`)

### T-006: Production Python package (milestone M3, owner: `prod-python-builder`)
- [x] C-015 Implement `pyproject.toml`, `src/x_view_predictor/`, FastAPI, CLI, and `scripts/train_production.py` (4-family distributional `PostViewPredictor` with pure-NumPy neural serving, `3.39 MB` bundle, `45.97 ms` p50)
- [x] C-016 Verify `ruff check src tests` (0 errors), `pytest -v` (18 passed), `5/5` zero-leak canaries, and `scripts/train_production.py --verify` (`42.06%` `usc_orig` / `44.82%` `avp_tech`) pass

### T-007: Upgraded TypeScript v2 module, benchmark report, CI, and framework docs (milestone M0/M3)
- [x] C-017 Archive `ts/sprout-post-predictor-legacy.ts` and implement zero-dep `ts/sprout-predictor-v2.ts` fixing all 9 bugs + Wave 1-4 math
- [x] C-018 Pass `node ts/test-sprout-v2.mjs` (`19/19` PASS) and verify real `usc_orig` lift (`51.96%` vs legacy `287.04%` = `5.52x`, `0.083 ms` p50)
- [x] C-019 Write `docs/BENCHMARK_REPORT.md` with all verified multi-metric numbers, 3 floor proofs, and 3 strategic options
- [x] C-020 Configure `.gitignore`, `.env.example`, `.github/workflows/ci.yml`, `README.md`, and complete all agent framework docs (`PROJECT_BRIEF.md` DRAFT, `PLAN.md`, `BOARD.md`, `CHECKLIST.md`, `DECISIONS.md`, `CHAT.md`, `CONVERSATIONS.md`, `docs/conversations/`, `LEDGER.md`, `HANDOFF.md`)

### T-008: Human conflict check resolution and brief lock (milestone M0/M3, owner: `james`)
- [ ] C-021 Resolve Conflict Check #1-#4 in `PROJECT_BRIEF.md` (`CHAT.md` `M-0002`)
- [ ] C-022 Decide strategic path (Option 1 renegotiate bounty bar, Option 2 add `+1h/+6h` cascade mode, or Option 3 ship Tier B2 + TS v2 into Sprout)
- [ ] C-023 Explicitly approve locking `PROJECT_BRIEF.md` as `Status: LOCKED`, Version 1

### T-009: Optional early-cascade velocity mode (backlog, milestone M3)
- [ ] C-024 Implement `t = +1h/+6h` velocity conditioning if James approves Option 2

### T-010: Live 14-day shadow-scoring harness (backlog, milestone M3)
- [ ] C-025 Build live shadow-scoring script against real X handles via cached TwitterAPI.io

### T-011: Open PR and confirm CI green (milestone M3)
- [ ] C-026 Open PR from `feat/post-view-predictor` to `main` and confirm both `ci` and `agent-docs-check` pass
