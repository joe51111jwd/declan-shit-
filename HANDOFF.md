# HANDOFF

Read this when you come back. Rewrite it fully at the end of every session. Keep it under one screen where possible. Facts only, no history (history lives in `LEDGER.md`).

## Current status
Active milestone: **M3 (Production Packaging & Bounty Resolution)** on branch `feat/post-view-predictor` (`M1` and `M2` Done). Waves 1-5 engineering is complete and verified: 11-model 5-family research Super-Ensemble (`41.33%` `usc_orig`, `33.37%` 14d Mirror = `47.99x` vs `recent_mean`, `44.52%` Tier B2 OOD `avp_tech`, `5/5` canaries), standalone production Python package (`T-006` Done: `src/x_view_predictor/`, `ruff` 0 errors, `18/18` pytest, `5/5` canaries, `3.39 MB` bundle, `45.97 ms` p50, zero `torch` at serving, `42.06%` `usc_orig` / `44.82%` `avp_tech` 5-fold OOF), upgraded zero-dependency TypeScript v2 (`T-007` Done: `19/19` Node 22 tests, `5.52x` vs legacy TS on real `usc_orig`), benchmark report (`docs/BENCHMARK_REPORT.md`), CI workflow, and framework docs. Brief lock and bounty submission are blocked on James (`T-008`, `CHAT.md` `M-0002`) because 3 independent proofs show raw linear `<= 15%` MAPE at `t = 0` sits below X's `24.9%-33.3%` identical-twin physical floor.

## What's next (ordered)
1. Get James's response to `CHAT.md` `M-0002` (`T-008`) resolving `PROJECT_BRIEF.md` Conflict Check #1-#4 (choose Option 1 renegotiate bounty bar, Option 2 `+1h/+6h` cascade mode, or Option 3 direct Sprout Tier B2 deployment) and explicitly approving locking `PROJECT_BRIEF.md` as Version 1.
2. Review and merge the PR opened from `feat/post-view-predictor` to `main` (`T-011`) once GitHub Actions `ci` and `agent-docs-check` finish green.

## Key facts

**Brief status:** `DRAFT`, Version `0` (4 open Conflict Check items awaiting human approval; never self-lock).

**Stack:** Python 3.12 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `pydantic`, `fastapi`, `uvicorn`, `httpx`; optional `fastembed`, `torch` exported to NumPy), zero-dependency Node 22 TypeScript (`ts/sprout-predictor-v2.ts`), GitHub Actions CI.

**Commands**
| Task | Command |
| --- | --- |
| Install Python pkg | `pip install -e ".[dev]"` |
| Run API locally | `uvicorn x_view_predictor.api:app --host 127.0.0.1 --port 8000` |
| Run CLI | `x-view-predictor predict --help` |
| Train & verify bundle | `OMP_NUM_THREADS=1 python scripts/train_production.py --verify` |
| Test Python | `OMP_NUM_THREADS=1 pytest -v` |
| Test TypeScript v2 | `node ts/test-sprout-v2.mjs` |
| Lint Python | `ruff check src tests` |

**Environment variables (names only, never values)**
| Name | Purpose | Where it is set |
| --- | --- | --- |
| `X_PREDICTOR_MODEL_DIR` | Path to trained Python model bundle (`artifacts/production_bundle`) | `.env` / host env |
| `TWITTERAPI_IO_KEY` | Optional TwitterAPI.io key for live handle timeline lookup (`~$0.00015/post`) | `.env` / host secret store |
| `X_API_BEARER_TOKEN` | Optional official X API v2 Bearer Token (cache heavily; `$0.16` cold) | `.env` / host secret store |
| `FXTWITTER_ENABLED` | Toggle free `api.fxtwitter.com/2/status/{id}` reply/quote target enrichment (`true\|false`) | `.env` / host env |
| `PREDICTOR_API_URL` | Base URL for Python FastAPI `/predict` called by `ts/sprout-predictor-v2.ts` `scorePostRemote()` | `.env` / host env |

**URLs**
| What | URL |
| --- | --- |
| Repo | `https://github.com/joe51111jwd/declan-shit-` |
| Production | Not deployed (local FastAPI / TS package pending `M-0002` decision) |
| Benchmark Report | `docs/BENCHMARK_REPORT.md` |

## Open chat threads
- Open threads: see the Open threads index in `CHAT.md`
- `M-0002` to `@james` (`blocker`): Resolve `PROJECT_BRIEF.md` Conflict Check #1-#4 (proven `24.9%-33.3%` physical floor vs `<= 15%` raw MAPE at `t = 0`), pick Option 1-3, and approve locking brief as Version 1 (`BOARD.md` `T-008`).

## Recent conversations
- 2026-12-12, Antigravity swarm: $1,000 X post view predictor bounty research, physical floor proof, and v2 packaging, [entry](docs/conversations/2026-12-12-antigravity-post-view-predictor-bounty.md).

## Open questions
- [ ] **James (`CHAT.md` `M-0002`, blocks `T-008` & brief lock):** Resolve Conflict #1 (`<= 15%` raw MAPE at `t = 0` vs proven `24.9%-33.3%` physical floor), Conflict #2 (exact metric formula `SRE` vs raw MAPE vs `log1pMAPE`), Conflict #3 (history source in live judging: caller DB vs TwitterAPI.io), and Conflict #4 (Python FastAPI/CLI vs pure TypeScript runtime).

## Gotchas and landmines
- **Style rule for James:** Never use em dashes or en dashes in anything written for James; use commas, periods, colons, or plain hyphens.
- **Strict 48-hour settlement gap:** Never read `views`/engagement from historical posts `< 48h` before `t_i`; keep their timestamps/text for 48h cadence only.
- **VM memory/CPU cap:** Run training and tests with `OMP_NUM_THREADS=1` (`n_jobs=1`, peak RAM `< 3.2 GB`).
- **Rollback path:** Unmodified legacy baseline is archived at `ts/sprout-post-predictor-legacy.ts`.
- **Free X timelines broken:** `api.fxtwitter.com/2/profile/{handle}` and `syndication.twitter.com` return 404/429; only `/2/status/{id}` works free for single reply/quote target posts.

## Last updated
- By: Antigravity swarm (`coordinator` + Wave 5)
- Date: 2026-12-12 14:25 America/New_York
- Last commit: pending PR commit on `feat/post-view-predictor`
