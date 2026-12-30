#!/usr/bin/env python3
"""Run the full speculative-decoding sweep on one GPU and write results/raw_runs.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RAW_CSV_PATH
from src.experiment import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefer-vllm",
        action="store_true",
        help="Probe vLLM speculative decoding. Use it only if the probe succeeds.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=RAW_CSV_PATH,
        help="Where to write the raw CSV.",
    )
    args = parser.parse_args()
    try:
        path = run_experiment(prefer_vllm=args.prefer_vllm, raw_csv_path=args.csv)
    except RuntimeError as exc:
        print(f"Experiment did not run: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
