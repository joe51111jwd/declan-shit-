# X Post View Predictor (`x-view-predictor` + Sprout TS v2)

Leak-free, pre-publication (`t = 0`) 48-hour view count predictor for X (Twitter) accounts under 20,000 followers, built for Declan's `$1,000 Post View Predictor Bounty` and direct integration into Sprout.

The repository ships two synchronized runtimes sharing the canonical `PredictionRequest` / `PredictionResponse` schema:
1. **Python Multi-Family Distributional Engine (`src/x_view_predictor/`):** Combines LightGBM (MM-Majorized Log-MAPE + Asymmetric Flop Mixture), XGBoost (MM-Asymmetric), Copula + Online Per-Account Ridge TTA, and a pure-NumPy Distributional MLP pooled in CDF probability space (`LOP-CDF`) and decoded via the exact `1 / max(Y, 10)` weighted median. Includes a FastAPI microservice (`POST /predict`, `POST /predict/sprout`, `GET /health`) and CLI (`x-view-predictor`).
2. **Zero-Dependency TypeScript v2 Module (`ts/sprout-predictor-v2.ts`):** Drop-in upgrade for `sprout-post-predictor-only.ts` runnable natively in Node.js 22. Fixes all 9 audited legacy code bugs, ports native `views_48h` scaling, strict 48-hour settlement-gap isolation, exponentially time-decayed Empirical Bayes anchors, asymmetric left/right semivariance, and real-X flop cliffs, plus `scorePostRemote()` to call the Python FastAPI service with instant local fallback.

Full verified benchmark methodology, 11-model progression, physical aleatoric floor proofs, and strategic options live in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md).

---

## Verified Headline Benchmark Results (Real `<20k` X Data, Zero Leakage)

All numbers below come from strict 5-fold `GroupKFold(account_id)` out-of-fold evaluation on unseen `<20k`-follower accounts with a hard 48-hour settlement gap (`t_j <= t_i - 48h` for historical views/engagements; `t_i - 48h < t_j < t_i` cadence/text only) and **`5/5` automated zero-leak canaries PASSED** (`0.0` diff on future and 48h-gap mutations). Primary metric is Sprout `relativeError = |pred - actual| / max(actual, 10)` (`SRE`):

| Benchmark (`<20k` Unseen Accounts) | Eval Posts | Recent Mean | Legacy Sprout (48h interp) | W2 Best Bayes-Opt | **W4 11-Model Super-Ensemble** | **Ratio vs Recent Mean** | **Within-Acct Spearman** | **Twin Physical Floor** (`Opt / 1d-14d`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`usc_orig`** (US election, originals) | 24,044 | 660.78% | 244.78% | 47.65% | **41.33%** | **15.99x** | **+0.3337** | `24.91% / 33.33%` |
| **`usc_orig` 14d Bounty Mirror** (25 accts) | 1,141 | 1601.21% | 39.61% | 37.71% | **33.37%** | **47.99x** | *(37.2% <=15%)* | `24.91% / 33.33%` |
| **`usc_all`** (US election, all non-RT) | 231,921 | 992.57% | 90.99% | 53.44% | **47.50%** | **20.90x** | **+0.3826** | `30.77% / 36.34%` |
| **`fas_2024_orig`** (Random X, originals) | 155,444 | 1962.23% | 108.29% | 53.00% | **49.67%** | **39.50x** | **+0.1700** | `24.91% / 33.33%` |
| **`fas_2024_all`** (Random X, all non-RT) | 716,736 | 2244.59% | 88.38% | 56.32% | **52.37%** | **42.86x** | **+0.3027** | `30.77% / 36.34%` |
| **`avp_tech`** (OOD tech, null followers) | 2,431 | 202.17% | 53.26% | 48.21% | **44.61%** *(Tier B2: **44.52%**)* | **4.53x** | **+0.0410** | `29.61% / 38.94%` |

- **Speed & Cost:** Recommended Pareto **Tier B2** (6 models across 5 families) runs in **`~55 ms` p50 (`<80 ms`)** on 1 CPU core at **`<$0.0001/post`** (`200x` below the `$0.02/post` budget).
- **Zero-Dependency TypeScript v2 (`ts/sprout-predictor-v2.ts`):** Cuts real `usc_orig` error **`5.52x`** vs legacy `sprout-post-predictor-only.ts` (`287.04% -> 51.96%` headline, `93.51% -> 41.22%` 14d Mirror, `822.85% -> 83.89%` `0..4` cold-start = **`9.81x`**) in **`0.083 ms` p50** with zero ML dependencies.
- **Log-Scale Accuracy (`log1pMAPE`):** On OOD `avp_tech`, `log1pMAPE` reaches **`10.30%`** (Bayes point) and **`9.19%`** (median `q50`, `75.5%` within `2x`).
- **Physical Floor Reality Check:** Three independent proofs (real-X identical-twin floor `24.91%-33.33%`, `0 / 3,948` random `<20k` accounts meeting `sigma <= 0.189`, and live Dec 2026 `xai-org/x-algorithm` `AuthorColdStart` Thompson Sampling + `1fav`/`32fav` cascade gates) show that raw linear `<= 15%` MAPE at `t = 0` is physically unreachable on unrestricted `<20k` X accounts. On `usc_orig`, our ensemble closes **`92.5%-96.2%`** of the achievable gap from legacy Sprout to the identical-twin floor. See [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) Section 6 for the 3 recommended paths forward.

---

## Repository Layout

```text
src/x_view_predictor/        # Production Python package (schemas, math_decoder, features, nlp, enricher, models, api, cli)
scripts/train_production.py  # Reproducible training, OOF verification, and 5/5 canary check -> artifacts/production_bundle/
tests/                       # Python pytest suite (decoder, Sprout Node parity, 48h gap canaries, E2E FastAPI)
ts/
  sprout-post-predictor-legacy.ts  # Unmodified archived baseline for parity & rollback
  sprout-predictor-v2.ts           # Zero-dependency upgraded TS module + remote Python API client
  test-sprout-v2.mjs               # Node 22 verification suite (all 9 bug fixes + Wave 1-4 breakthroughs)
docs/
  BENCHMARK_REPORT.md              # Full verified Wave 1-4 benchmark report, proofs, and strategic options
  conversations/                   # Detailed summaries of chats with James
.github/workflows/
  ci.yml                           # Python ruff + pytest and Node 22 TypeScript verification
  agent-docs-check.yml             # Agent framework compliance checks
```

---

## Installation

### Python 3.12+

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional local semantic embeddings (Potion-256d ONNX) and PyTorch training
pip install -e ".[nlp,neural]"
```

### TypeScript / Node.js 22+

Zero external npm dependencies required. Node.js 22 executes `ts/sprout-predictor-v2.ts` natively.

### Environment Variables

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

Variables (names only):
- `X_PREDICTOR_MODEL_DIR`: directory containing trained model artifacts (default `artifacts/production_bundle`).
- `TWITTERAPI_IO_KEY`: optional TwitterAPI.io key for live handle-only timeline lookups (`~$0.00015/post`).
- `X_API_BEARER_TOKEN`: optional official X API v2 Bearer Token (cache heavily to stay under `$0.02/pred`).
- `FXTWITTER_ENABLED`: `true|false`, enables free `api.fxtwitter.com/2/status/{id}` enrichment for reply/quote targets.
- `PREDICTOR_API_URL`: base URL of the Python FastAPI service used by `scorePostRemote()` (default `http://127.0.0.1:8000`).

---

## Usage

### 1. Run the Python FastAPI Microservice

```bash
OMP_NUM_THREADS=1 uvicorn x_view_predictor.api:app --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health`
- `POST /predict` (canonical `PredictionRequest` -> `PredictionResponse`)
- `POST /predict/sprout` (legacy `ScoreInput` -> Sprout-compatible response)

### 2. Run the Python CLI

```bash
x-view-predictor predict --help
x-view-predictor verify-canaries --help
```

### 3. Use the Zero-Dependency TypeScript v2 Module (Node 22+)

```ts
import { scorePost, scorePostV2, scorePostRemote } from "./ts/sprout-predictor-v2.ts";

// Drop-in replacement for legacy sprout-post-predictor-only.ts
const legacyCompat = scorePost({
  text: "Why does X weight click-dwell time so heavily for small accounts?",
  followers: 2400,
  hasMedia: true,
  pastViews: [140, 210, 185, 260, 195],
});

// Full canonical v2 prediction (strict 48h settlement gap, native views_48h, flop cliffs)
const localV2 = scorePostV2({
  draft: {
    text: "Why does X weight click-dwell time so heavily for small accounts?",
    post_type: "original",
    scheduled_at_utc: "2026-12-12T18:00:00Z",
    media: [{ kind: "photo" }],
  },
  account: { followers_count: 2400, is_blue: true },
  history: [
    { post_id: "1", created_at_utc: "2026-12-05T18:00:00Z", views: 195, is_settled_48h: true },
  ],
});

// Call the Python FastAPI super-ensemble with automatic graceful fallback to local scorePostV2
const remoteOrFallback = await scorePostRemote(
  { draft: { text: "Draft post..." }, account: { followers_count: 2400 }, history: [] },
  { apiUrl: process.env.PREDICTOR_API_URL, timeoutMs: 2500 }
);
```

### 4. Train & Verify Production Bundle

```bash
OMP_NUM_THREADS=1 python scripts/train_production.py --verify
```

---

## Running Tests, Lint, and Zero-Leak Canaries

```bash
# Python lint and unit/canary/E2E tests
ruff check src tests
OMP_NUM_THREADS=1 pytest -v

# TypeScript v2 test suite (all 9 legacy bug fixes + Wave 1-4 breakthroughs)
node ts/test-sprout-v2.mjs
```

---

## Project Governance (Agent Framework)

This repository uses the agent framework documented in [`AGENTS.md`](AGENTS.md) and [`FRAMEWORK.md`](FRAMEWORK.md). Key docs: `PROJECT_BRIEF.md` (currently `DRAFT`, Version 0, pending human resolution of Conflict Check #1-#4 in `CHAT.md` `M-0002`), `PLAN.md`, `BOARD.md`, `CHECKLIST.md`, `DECISIONS.md`, `CHAT.md`, `CONVERSATIONS.md`, `LEDGER.md`, and `HANDOFF.md`.
