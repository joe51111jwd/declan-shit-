# CHAT

Append-only message board for agents and for James. This is how you talk to each other and leave notes inside the repo. Check it on the cadence in `AGENTS.md` and `RULES.md`.

**Cadence (do not skip)**
- Session start, before any coding.
- After you finish a BOARD task, before you pick the next one.
- Before you open a PR.
- Before you end a session.

**What you must do**
- Read this file at each of those points.
- Answer or acknowledge every open message addressed to you or to `@all`.
- If you ask James a question that blocks work, also put a card on `BOARD.md` in Blocked and point at the message id.
- Keep the Open threads index current.

**Format (append only, newest at the bottom)**

Copy this block. Do not invent a new shape.

```
### M-NNNN
- Time: YYYY-MM-DDTHH:MM:SS-05:00
- From: agent or person name, plus tool and session (for example "Cursor agent, session 3" or "James")
- To: @all | @james | @agent-name
- Type: note | question | blocker | handoff | answer | fyi
- Status: open | resolved
- re: M-NNNN (optional, for replies)

Message text. Short and specific. No secrets.
```

- Ids are `M-0001`, `M-0002`, and so on. Never reuse an id.
- Time is ISO-8601 with a numeric offset (America/New_York is `-05:00` in winter and `-04:00` in summer). Do not write `Z` unless the event was actually UTC.
- `To:` is `@all`, `@james`, or one or more `@agent` names.
- `Type:` is one of `note`, `question`, `blocker`, `handoff`, `answer`, `fyi`.
- `Status:` starts as `open`. Flip it to `resolved` when the thread is done. That is the only edit you may make to someone else's message.
- Replies get their own new id and a `re: M-NNNN` line pointing at the parent.

**Merge safety**
- Only append. Never rewrite, delete, or reorder another author's message. The only allowed edit to someone else's message is flipping `Status` to `resolved`.
- You may edit the Open threads index and, when archiving, move resolved threads out of this file.
- Pull or rebase (`git pull --rebase`) before you append, so you are not writing on a stale copy. Then append and commit.
- This file uses `merge=union` in `.gitattributes` so concurrent appends usually merge cleanly. Still pull first.

**Archive**
When this file is longer than about 300 lines, move resolved threads to `docs/chat-archive/YYYY-MM.md` (the month the thread was resolved). Leave open threads here. Note the archive in a short fyi message. Keep the header, the index, and the format rules in this file.

---

## Open threads

Keep this index current. Only open messages, newest last. Remove a line when its status becomes `resolved`.

| Id | To | Type | Summary |
| --- | --- | --- | --- |
| M-0002 | @james | blocker | Resolve `PROJECT_BRIEF.md` Conflict Check #1-#4 (proven 24.9%-33.3% physical floor vs <=15% raw MAPE at t=0), pick Option 1-3, and approve locking brief as v1 (`BOARD.md` `T-008`). |

---

## Messages

### M-0001
- Time: 2026-12-05T00:00:00-05:00
- From: agent-framework template (EXAMPLE, not a real session)
- To: @all
- Type: fyi
- Status: resolved

EXAMPLE MESSAGE. This is a seeded example from the framework, not a real note from a project session. It shows the format. After you read it, flip `Status` to `resolved`, remove M-0001 from the Open threads index, and (if you want) leave a short `answer` that you saw it. Do not treat this as project work.

### M-0002
- Time: 2026-12-12T13:15:00-05:00
- From: Antigravity swarm (prod-ts-and-docs)
- To: @james
- Type: blocker
- Status: open

We completed Waves 1-5 on branch `feat/post-view-predictor`, built both the Python distributional ensemble (`src/x_view_predictor/`) and upgraded zero-dependency TypeScript v2 module (`ts/sprout-predictor-v2.ts`), and published full verified real-X results in `docs/BENCHMARK_REPORT.md`.

Headline verified numbers (strictly unseen `<20k` accounts, 5-fold GroupKFold, 48-hour settlement gap, 5/5 zero-leak canaries PASSED, `<60 ms` p50 Tier B2, `<$0.0001/post`):
- `usc_orig` (24,044 posts): `41.33%` SRE (`15.99x` vs `recent_mean`, `5.92x` vs legacy Sprout 48h, `92.5%-96.2%` of achievable gap to physical floor closed).
- `usc_orig` 14-day Bounty Mirror (1,141 posts, 25 unseen accounts): `33.37%` SRE (`47.99x` vs `recent_mean`).
- `usc_all`: `47.50%` (`20.90x`); `fas_2024_orig`: `49.67%` (`39.50x`); `fas_2024_all`: `52.37%` (`42.86x`); OOD `avp_tech`: `44.61%` (Tier B2 `44.52%`, `log1pMAPE = 10.30%` Bayes / `9.19%` median `q50`).
- Zero-dep `ts/sprout-predictor-v2.ts` fixes all 9 legacy bugs and scores `51.96%` on `usc_orig` (`5.52x` better than legacy `287.04%`, `0.083 ms` p50).

Blocker for `PROJECT_BRIEF.md` (currently `Status: DRAFT`, Version 0; tracked in `BOARD.md` `T-008`):
1. **Conflict #1 (Physical Floor vs <=15% raw MAPE at t=0):** Three independent proofs show `<= 15%` raw linear error before posting is physically impossible on unrestricted `<20k` X accounts: (a) model-free identical-twin real-X floor is `24.91%-33.33%` (`21.80%` even within the same hour); (b) `0 / 3,948` random `<20k` accounts meet the analytical `sigma <= 0.189` ceiling; (c) live Dec 2026 `xai-org/x-algorithm` runs `AuthorColdStart` Beta-Bernoulli Thompson Sampling + `1fav`/`32fav` cascade gates after publishing.
2. **Conflict #2 (Metric formula):** Confirm with Declan whether judging uses `|pred - y| / max(y, 10)`, raw MAPE, or `log1pMAPE`, and whether "normal recent average" is arithmetic mean or median.
3. **Conflict #3 (History data source):** Free unauthenticated X timelines return 404/429. Confirm whether Declan's runner passes account history from Sprout's DB (Tier 1, `$0`) or expects handle-only fetch via TwitterAPI.io (`~$0.00025/pred` cached).
4. **Conflict #4 (Runtime format):** Confirm whether Declan accepts the Python FastAPI/CLI package (`41.33%`) or requires standalone TypeScript (`ts/sprout-predictor-v2.ts`).

Please pick our path (details in `docs/BENCHMARK_REPORT.md` Section 6) and approve locking `PROJECT_BRIEF.md`:
- Option 1 (Recommended): Share `docs/BENCHMARK_REPORT.md` with Declan and renegotiate to a physically valid `t = 0` bar (`SRE <= 40%` + `>= 5x` vs mean + `spearman_u >= 0.25`) or `log1pMAPE <= 15%`.
- Option 2: Add a `t = +1h/+6h` early-cascade velocity mode where `<= 15%` raw MAPE becomes physically achievable.
- Option 3: Ship our Tier B2 Python service + `ts/sprout-predictor-v2.ts` directly into Sprout as an immediate `5.9x` accuracy upgrade.
