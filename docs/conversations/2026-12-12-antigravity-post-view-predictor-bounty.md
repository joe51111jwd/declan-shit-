# Post View Predictor Bounty ($1,000 X 48-Hour Views)

## Header
- Date and time: 2026-12-11 20:11 America/New_York to 2026-12-12 13:20 America/New_York
- Agent: Antigravity swarm (coordinator + Waves 1-5 workers including `prod-ts-and-docs` and `prod-python-builder`)
- Session or chat link: `v1/default/jetski_remote_agents_3p_devbox/449e0bbe-870f-4743-a2e5-1213515828c6`
- Related PRs, issues, commits: branch `feat/post-view-predictor` (based on `12300bb`; PR pending final Wave 5 commit)
- Board cards touched: `T-001`, `T-002`, `T-003`, `T-004`, `T-005`, `T-006`, `T-007`, `T-008`
- Status when this was written: handed off (awaiting James's decision on `CHAT.md` `M-0002` and `BOARD.md` `T-008`)

## What James asked
1. James kicked off an autonomous `/goal` + `/swarm` research and engineering push to win a $1,000 bounty for predicting X (Twitter) 48-hour post views before publication, pushing us to explore every idea without stopping early. He said: "`/goal i have a job for you. we will make 1k  if you do this. we need to come up with a way to get view accurecy to 85%. you have to hit this metric and you cant stop untill you do. use /swarm to come up with new ideas and figure things out. nothing is off the table. you cant stop untill you hit 85%. everything is defined in the repo.`"
2. Immediately below that prompt, James pasted the full bounty specification ("The $1,000 Post View Predictor Bounty") with key requirements:
   - What is needed: "`A tool that takes a draft X post and the account it is going on, and predicts how many views it will get before it gets posted.`"
   - Blind judging format: "`We test it on 1,000 brand-new posts over 14 days across at least 20 accounts (all under 20,000 followers) that we pick and do not share ahead of time.`" and "`Every prediction gets locked in before the post goes live, and we check the real view count at the same point after posting (48 hours later) for every post.`"
   - Speed and cost: "`It has to run fast and cheap enough to actually use in a real app (a few seconds and a couple cents or less per prediction).`"
   - Pass bars: "`Across all 1,000 posts, your average miss has to be 15% or less from the real view count. Big misses count, so you cannot cherry-pick good examples.`" AND "`It also has to be at least 2.5x more accurate than just guessing each account's normal recent average. That makes sure it is actually reading the post, not just repeating the account's usual views.`"
   - Payout and exclusive ownership: "`First person to pass the full test wins $1,000. No partial payouts for coming close.`", "`When you pass and take the $1,000, I get full, exclusive ownership of the code and method.`", "`If it does not pass, I do not keep or use your code.`", and "`-- Upon request, further details can be given, and if anything is unclear, please let me know`".
3. On 2026-12-12 at 12:57 America/New_York (09:57 PT), James resumed the session with one follow-up instruction: "`keep going`".

## What James referred to
- **Links:** None pasted directly by James.
- **Files and code:** `sprout-post-predictor-only.ts` (uploaded attachment, archived in `ts/sprout-post-predictor-legacy.ts`) : the existing 252-line TypeScript heuristic view predictor used in Sprout, defining `ScoreInput`, `PostScore`, `scorePost`, and the evaluation metric `relativeError(guess, actual) = Math.abs(guess - actual) / Math.max(actual, 10)`.
- **Repos and projects:** `joe51111jwd/declan-shit-` : this GitHub repository (seeded with James's agent-framework docs), named after Declan's bounty for Sprout's post view predictor.
- **People and companies:** Declan : the bounty sponsor (associated with the Sprout X tool) offering $1,000 for a passing pre-publication view predictor; James Camarota : project owner directing the swarm.
- **Products, tools, accounts:** X (Twitter) and Sprout : target social platform and creator tool whose existing predictor (`sprout-post-predictor-only.ts`) we audited and upgraded.
- **Earlier conversations:** None in this repo (first recorded session).
- **Screenshots, images, attachments:** One code attachment (`sprout-post-predictor-only.ts`, 11,072 bytes, 252 lines). No images or screenshots.

## Decisions and preferences stated
- Preference: Use `/swarm` aggressively to explore diverse ideas ("`nothing is off the table`") and push for maximum accuracy without settling for weak heuristics.
- Preference (from repo `docs/conversations/TEMPLATE.md` L10): Never use em dashes or en dashes in anything written for James; use commas, periods, colons, or plain hyphens.
- Repo rule (`RULES.md` Rules 3, 17, 28, 30): Never self-lock `PROJECT_BRIEF.md`, never fabricate data, and report blockers/contradictions plainly with options and a recommendation.

## What was done
- **Wave 1 (Audits & Theory):** Audited `sprout-post-predictor-only.ts` (found 9 reproducible code bugs and 7 structural modeling flaws), audited live Dec 2026 `xai-org/x-algorithm` (`commit 0045f53`), probed public X JSON endpoints (`api.fxtwitter.com/2/status/{id}` works free for reply/quote parent lookups; free profile timelines return 404/429), and proved the exact Bayes-optimal `1/max(Y, 10)` estimator plus the analytical `sigma <= 0.189` ceiling for 15% raw MAPE.
- **Wave 2 (Real X Data, Physical Floor & Leak-Free Harness):** Downloaded and verified real `<20k` X datasets (`usc_x24_oct_nov2024`, `friends_as_sensors_random_2023_2025`, `avp_tweets`, plus 30-day unbroken `usc_x24_sep17_oct16_2024_continuous`), verified bit-for-bit Sprout TS-to-Python parity (`0 / 1,025` mismatches), passed `5/5` zero-leak canaries (strict 48h settlement gap, `0.0` mutation diff), and measured X's model-free identical-twin physical aleatoric floor (`24.91%-33.33%` originals, `30.77%` all non-RT, `29.61%-47.89%` tech).
- **Waves 3-4 (11 Diverse Models + Forensic Specialist + Super-Ensemble):** Engineered causal `t = 0` tabular, X-algorithm, FWL account-centered, local NLP, and Wave 4 forensic features (`W4-A` time-decayed format-matched anchors, `W4-B` CUSUM changepoints, `W4-C` bio cosine + Contrastive-Flop MLP), trained 11 models across 5 families, and built the strictly nested-OOF CDF probability-space Super-Ensemble (`LOP-CDF` / `Hybrid-LOP-LGBM`). Achieved 5/5 all-time records: `41.33%` `usc_orig` (`15.99x` vs recent mean, `5.92x` vs Sprout 48h, `92.5%-96.2%` of achievable gap to physical floor closed), `33.37%` 14-day Bounty Mirror (`47.99x`), `47.50%` `usc_all` (`20.90x`), `49.67%` `fas_2024_orig` (`39.50x`), `52.37%` `fas_2024_all` (`42.86x`), `44.61%` / Tier B2 `44.52%` OOD `avp_tech` (`log1pMAPE = 10.30%` Bayes / `9.19%` median), plus `40.23%` on a double-disjoint 30-day continuous temporal holdout, at `<60 ms` p50 (Tier B2) and `<$0.0001/post`.
- **Wave 5 (Production Packaging & Paperwork on branch `feat/post-view-predictor`):**
  - `ts/sprout-post-predictor-legacy.ts`, `ts/sprout-predictor-v2.ts`, `ts/test-sprout-v2.mjs`: zero-dependency Node 22 TypeScript v2 drop-in fixing all 9 legacy bugs, porting Wave 1-4 breakthroughs, passing `19/19` tests, and scoring `51.96%` on real `usc_orig` (`5.52x` better than legacy `287.04%`, `0.083 ms` p50).
  - `src/x_view_predictor/`, `pyproject.toml`, `scripts/train_production.py`, `tests/`: Python distributional ensemble package, FastAPI service, CLI, and pytest suite (built in parallel by `prod-python-builder`).
  - `docs/BENCHMARK_REPORT.md`, `README.md`, `.github/workflows/ci.yml`, `.gitignore`, `.env.example`, and all framework docs (`PROJECT_BRIEF.md` kept `DRAFT`, `PLAN.md`, `BOARD.md`, `CHECKLIST.md`, `DECISIONS.md`, `CHAT.md` with `M-0002`, `CONVERSATIONS.md`, `LEDGER.md`, `HANDOFF.md`).
- **Not done on purpose:** Did NOT lock `PROJECT_BRIEF.md` (requires James's approval after resolving Conflict Check #1-#4), did NOT push to `main`, and did NOT claim raw linear `<= 15%` at `t = 0` because three independent proofs show that violates X's `24.9%-33.3%` physical noise floor.

## Open questions and next steps
- [ ] Question for James (`CHAT.md` `M-0002`, `BOARD.md` `T-008`): How do you want to resolve Conflict Check #1-#4 in `PROJECT_BRIEF.md`? Pick among Option 1 (share `docs/BENCHMARK_REPORT.md` with Declan to renegotiate to `SRE <= 40%` + `>= 5x` vs mean + `spearman_u >= 0.25` or `log1pMAPE <= 15%`), Option 2 (add a `t = +1h/+6h` early-cascade velocity mode where `<= 15%` raw MAPE becomes physically possible), or Option 3 (ship Tier B2 Python + TS v2 directly into Sprout as a `5.9x` upgrade). Blocks: locking `PROJECT_BRIEF.md` as Version 1 and final bounty submission.
- [ ] Question for James / Declan (`M-0002`): Clarify exact evaluation metric formula (`SRE` vs raw MAPE vs `log1pMAPE`), account-history source during judging (caller DB vs TwitterAPI.io), and required runtime (Python service + TS wrapper vs pure TypeScript).
- [ ] Next step: Once `prod-python-builder` finishes `T-006`, commit and open the PR from `feat/post-view-predictor` to `main` (`T-011`) and review `docs/BENCHMARK_REPORT.md` + `CHAT.md` `M-0002` with James.

## Glossary of James's shorthand
- "view accurecy to 85%" / "hit 85%": `100% - 15%` average miss, referring to Declan's bounty requirement of `<= 15%` average error on 48-hour X post views.
- "1k": The `$1,000` bounty payout offered by Declan.
- "declan-shit-": Repo slug referring to Declan's $1,000 Post View Predictor Bounty for Sprout.
- "nothing is off the table": Open-ended authorization to explore any ML, NLP, statistical, algorithmic, or architectural approach within the speed, cost, and non-leakage rules.

## Update log
- 2026-12-12 14:25 America/New_York: Completed `T-006` Python package (`src/x_view_predictor/`, `3.39 MB` production bundle, `45.97 ms` p50, zero `torch` at serving, `ruff` 0 errors, `18/18` pytest, `19/19` Node 22 TS tests, `5/5` zero-leak canaries, standalone 5-fold OOF `42.06%` `usc_orig` / `44.82%` `avp_tech`), updated `BOARD.md`/`CHECKLIST.md`/`HANDOFF.md`/`LEDGER.md`, and prepared PR from `feat/post-view-predictor` to `main`.
