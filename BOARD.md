# BOARD

Kanban board. The work queue for every agent.

**Card format (one line each)**

`- T-NNN | P0-P3 | owner | CHECKLIST ref | title (milestone)`

- **ID:** `T-NNN`, never reused.
- **Priority:** P0 drop everything, P1 must have for the milestone, P2 should have, P3 nice to have.
- **Owner:** agent or person name, or `unassigned`.
- **CHECKLIST ref:** the task checklist in `CHECKLIST.md` (for example `CHECKLIST.md#t-001`) or item IDs (`C-001..C-004`).
- **Milestone:** the `PLAN.md` milestone it belongs to (`M1`).

**Rules**
1. Take the **top card in Next**. Move it to In Progress and set yourself as owner before you start.
2. Never work on something that is not on the board. Add a card (and a checklist item) first.
3. Every card must trace to a milestone in `PLAN.md`. If it cannot, it is scope creep: park it in Backlog and tell the user.
4. Blocked cards get a reason and what unblocks them on an indented line below. If the blocker is a question for James in `CHAT.md`, include the message id.
5. Done cards get the commit or PR reference. Do not move a card to Done until the definition of done in `CHECKLIST.md` is met.
6. Keep Next ordered by priority, then by dependency. Limit Next to about 5 cards and In Progress to one per agent.
7. Never delete cards. Done cards stay, so the history survives. Archive to `LEDGER.md` if the list gets long.

## Backlog
- T-009 | P2 | unassigned | CHECKLIST.md#t-009 | Optional early-cascade velocity mode (t=+1h/+6h) if James chooses Option 2 for <=15% raw MAPE (M3)
- T-010 | P3 | unassigned | CHECKLIST.md#t-010 | Live 14-day shadow-scoring harness against real X handles via cached TwitterAPI.io (M3)

## Next
- T-011 | P1 | coordinator | CHECKLIST.md#t-011 | Open PR from feat/post-view-predictor to main and confirm ci + agent-docs-check pass (M3)

## In Progress
<!-- One card per agent. -->

## Blocked
- T-008 | P0 | james | CHECKLIST.md#t-008 | Resolve PROJECT_BRIEF.md Conflict Check #1-#4, choose bounty path (Options 1-3), and approve locking brief as v1 (M0/M3)
  - Blocked by: Proven 24.9%-33.3% identical-twin physical floor conflicts with <=15% raw MAPE at t=0, plus open evaluation formula, history source, and runtime questions (`CHAT.md` `M-0002`). Unblocks when: James replies to `M-0002` with resolution and explicit approval to lock `PROJECT_BRIEF.md`.

## Done
- T-001 | P1 | wave1-swarm | CHECKLIST.md#t-001 | Audit sprout-post-predictor-only.ts, live Dec 2026 x-algorithm, public X endpoints, and Bayes-MAPE theory (M0) | research reports verified, 2026-12-12
- T-002 | P1 | wave2-swarm | CHECKLIST.md#t-002 | Acquire real <20k X datasets, measure identical-twin physical floor, and certify leak-free benchmark harness (M1) | 5/5 canaries & 0/1,025 parity verified, 2026-12-12
- T-003 | P1 | wave3-swarm | CHECKLIST.md#t-003 | Engineer causal t=0 features + NLP and train 10 diverse distributional models across 4 families (M2) | 5-fold GroupKFold OOF verified, 2026-12-12
- T-004 | P1 | wave4-forensic-booster | CHECKLIST.md#t-004 | Run worst-200 forensic autopsy, build W4-A/B/C regime specialist (S1), and prove 30-day continuous temporal holdout (M2) | 5/5 canaries & 30d mirror verified, 2026-12-12
- T-005 | P1 | wave4-super-ensemble | CHECKLIST.md#t-005 | Build nested-OOF 11-model CDF probability-space Super-Ensemble and Pareto Tier B2 analysis (M2) | 5/5 all-time records verified, 2026-12-12
- T-006 | P1 | prod-python-builder | CHECKLIST.md#t-006 | Package production Python predictor (src/, CLI, FastAPI, training script, pytest) (M3) | ruff 0 errors, 18/18 pytest, 5/5 canaries, 3.39 MB bundle (45.97 ms p50), 2026-12-12
- T-007 | P1 | prod-ts-and-docs | CHECKLIST.md#t-007 | Ship upgraded TypeScript v2 module, benchmark report, CI workflow, README, and agent framework docs (M0/M3) | branch feat/post-view-predictor, 2026-12-12
