"""Exact Node v22 bit-for-bit parity test against `sprout-post-predictor-only.ts`."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from x_view_predictor.sprout_baseline import (
    format_score_basis,
    format_score_line,
    js_round,
    relative_error,
    score_post,
    utf16_len,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_TS_PATHS = (
    Path("/home/antigravity/data/reference/sprout-post-predictor-only.ts"),
    REPO_ROOT / "ts/sprout-post-predictor-legacy.ts",
)


def _find_ts_reference() -> Path | None:
    for p in CANDIDATE_TS_PATHS:
        if p.exists():
            return p
    return None


def test_js_round_and_utf16_len_basics() -> None:
    assert js_round(0.5) == 1
    assert js_round(2.5) == 3  # JS Math.round(2.5) === 3 (unlike Python banker's round)
    assert js_round(1.5) == 2
    assert js_round(-0.5) == 0
    assert utf16_len("hello") == 5
    assert utf16_len("🚀") == 2  # Surrogate pair in UTF-16!
    assert relative_error(50.0, 100.0) == pytest.approx(0.5)
    assert relative_error(50.0, None) is None


def test_sprout_node_v22_bit_for_bit_parity() -> None:
    node_bin = shutil.which("node")
    ts_path = _find_ts_reference()
    if node_bin is None or ts_path is None:
        pytest.skip("Node.js or sprout-post-predictor-only.ts reference not present")

    rng = np.random.default_rng(2026)
    cases: list[dict[str, Any]] = [
        {"text": "", "followers": 0},
        {"text": "Short", "followers": None},
        {"text": "Check this https://example.com?utm_source=x", "followers": 500, "hasMedia": True},
        {"text": "🚀" * 20 + " long emoji post?", "followers": 99.5, "mediaKind": "video"},
        {"text": "Hey @grok can you explain this? " + "a" * 270, "followers": 1000, "mediaKind": "photo", "photoCount": 3},
        {"text": "Let's connect! DM me for link in bio", "followers": 2500, "mediaKind": "gif", "pinned": True, "trendMatch": True},
        {"text": "Exactly 5 past views boundary test", "followers": 100, "pastViews": [10, 20, 30, 40, 50]},
        {"text": "Only 4 past views fallback test", "followers": 100, "pastViews": [10, 20, 30, 40]},
        {"text": "Momentum surge test", "followers": 3000, "pastViews": [20, 25, 22, 18, 24, 90, 110, 140]},
        {"text": "Momentum drop test", "followers": 3000, "pastViews": [200, 180, 220, 250, 210, 40, 35, 30]},
    ]
    # Add 60 randomized stress cases
    media_opts = [None, "photo", "video", "gif"]
    for _ in range(60):
        n_hist = int(rng.integers(0, 36))
        past = [float(int(np.exp(rng.uniform(0.5, 9.0)))) for _ in range(n_hist)]
        body = " ".join(["word"] * int(rng.integers(1, 60)))
        if rng.random() < 0.3:
            body += "?"
        if rng.random() < 0.2:
            body += " @grok"
        if rng.random() < 0.2:
            body += " dm me"
        if rng.random() < 0.3:
            body += " https://t.co/abc123?q=1"
        cases.append(
            {
                "text": body,
                "followers": None if rng.random() < 0.1 else float(int(10 ** rng.uniform(0, 6.2))),
                "mediaKind": media_opts[int(rng.integers(0, 4))],
                "photoCount": int(rng.integers(1, 5)),
                "pastViews": past,
                "pinned": bool(rng.random() < 0.15),
                "trendMatch": bool(rng.random() < 0.2),
            }
        )

    js_script = f"""
import {{ scorePost, formatScoreLine, formatScoreBasis, relativeError }} from {json.dumps(str(ts_path))};
const cases = JSON.parse(process.argv[1]);
const results = cases.map((c) => {{
  const s = scorePost(c);
  return {{
    score: s,
    line: formatScoreLine(s),
    basis: formatScoreBasis(s),
    relErr100: relativeError(s.views7d, 100),
    relErr5: relativeError(s.views7d, 5),
  }};
}});
process.stdout.write(JSON.stringify(results));
"""
    proc = subprocess.run(
        [node_bin, "--experimental-strip-types", "--input-type=module", "-e", js_script, json.dumps(cases)],
        capture_output=True,
        text=True,
        check=True,
    )
    node_results = json.loads(proc.stdout)

    keys_to_match = (
        "baseline24h", "views24h", "views7d", "low24h", "high24h", "low7d", "high7d",
        "breakoutPct", "lift", "factors", "reasons", "pinned", "followerTier",
        "anchor", "historyPosts", "anchorViews7d",
    )
    for idx, (inp, nr) in enumerate(zip(cases, node_results, strict=True)):
        py_s = score_post(inp)
        for k in keys_to_match:
            assert py_s[k] == nr["score"][k], f"Mismatch on case {idx} key {k}: py={py_s[k]} vs node={nr['score'][k]}"
        assert format_score_line(py_s) == nr["line"], f"Line mismatch on case {idx}"
        assert format_score_basis(py_s) == nr["basis"], f"Basis mismatch on case {idx}"
        assert math.isclose(relative_error(py_s["views7d"], 100) or 0.0, nr["relErr100"], rel_tol=1e-12)
        assert math.isclose(relative_error(py_s["views7d"], 5) or 0.0, nr["relErr5"], rel_tol=1e-12)
