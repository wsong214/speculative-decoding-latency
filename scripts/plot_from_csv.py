#!/usr/bin/env python3
"""Redraw the latency chart from results/raw_runs.csv.

If the CSV is missing, this script exits with an error. It never plots sample
or placeholder numbers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURE_PATH, RAW_CSV_PATH


REQUIRED_COLUMNS = {
    "group",
    "method",
    "draft_length",
    "decode_tokens_per_s",
    "acceptance_rate",
    "ttft_s",
}


def load_runs(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No raw CSV at {csv_path}. Run the GPU experiment first. "
            "This script will not plot fake data."
        )
    import pandas as pd

    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"{csv_path} exists but has no rows. Refusing to plot.")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
    return frame


def plot_runs(frame, figure_path: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = frame.copy()
    frame["decode_tokens_per_s"] = pd.to_numeric(frame["decode_tokens_per_s"], errors="coerce")
    frame["draft_length"] = pd.to_numeric(frame["draft_length"], errors="coerce")

    groups = [group for group in ["factual", "reasoning", "code", "awkward"] if group in set(frame["group"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * max(len(groups), 1), 4.0), sharey=True)
    if len(groups) == 1:
        axes = [axes]

    for axis, group in zip(axes, groups):
        subset = frame[frame["group"] == group]
        baseline = subset[subset["method"] == "target_greedy"]["decode_tokens_per_s"].mean()
        spec = (
            subset[subset["method"] == "speculative"]
            .groupby("draft_length")["decode_tokens_per_s"]
            .mean()
            .sort_index()
        )
        axis.axhline(baseline, color="black", linestyle="--", label="target-only greedy")
        axis.plot(spec.index.tolist(), spec.values.tolist(), marker="o", label="speculative")
        axis.set_title(group)
        axis.set_xlabel("draft length")
        axis.set_xticks(sorted(spec.index.dropna().unique().tolist()) or [2, 4, 8])
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("decode tokens / sec")
    axes[-1].legend(loc="best")
    fig.suptitle("Decode rate by prompt group (from measured CSV)")
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=140)
    plt.close(fig)


def print_summary(frame) -> None:
    import pandas as pd

    work = frame.copy()
    for column in ["acceptance_rate", "ttft_s", "decode_tokens_per_s"]:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    summary = (
        work.groupby(["group", "method", "draft_length"], dropna=False)[
            ["acceptance_rate", "ttft_s", "decode_tokens_per_s"]
        ]
        .mean()
        .reset_index()
    )
    print(summary.to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RAW_CSV_PATH)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    args = parser.parse_args()
    try:
        frame = load_runs(args.csv)
        print_summary(frame)
        plot_runs(frame, args.figure)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
