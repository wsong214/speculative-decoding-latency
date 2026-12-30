#!/usr/bin/env python3
"""Compare speculative greedy output with target-only greedy output on a few prompts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CORRECTNESS_CSV_PATH
from src.correctness import run_correctness_check, summarize_correctness
from src.models import load_models, require_cuda


def main() -> int:
    try:
        device = require_cuda()
        tokenizer, draft_tokenizer, target, draft = load_models(device)
        rows = run_correctness_check(
            target, draft, tokenizer, draft_tokenizer, device
        )
    except RuntimeError as exc:
        print(f"Correctness check did not run: {exc}", file=sys.stderr)
        return 1
    print(summarize_correctness(rows))
    print(f"Wrote {CORRECTNESS_CSV_PATH}")
    mismatches = [row for row in rows if not row["match"]]
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
