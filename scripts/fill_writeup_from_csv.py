#!/usr/bin/env python3
"""Fill writeup tables from a real raw CSV. Refuse to invent numbers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CORRECTNESS_CSV_PATH, RAW_CSV_PATH, RUN_META_PATH

WRITEUP_PATH = ROOT / "writeup" / "lab_writeup.md"


def _mean_table(frame, group: str) -> str:
    import pandas as pd

    subset = frame[frame["group"] == group].copy()
    for column in ["acceptance_rate", "ttft_s", "decode_tokens_per_s"]:
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
    subset["matches_target_greedy"] = subset["matches_target_greedy"].map(
        lambda value: str(value).lower() == "true"
    )
    rows = [
        "| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    order = [("target_greedy", None), ("speculative", 2), ("speculative", 4), ("speculative", 8)]
    # groupby uses NaN for blank draft_length
    for method, draft_length in order:
        if method == "target_greedy":
            part = subset[subset["method"] == "target_greedy"]
            draft_label = ""
        else:
            part = subset[
                (subset["method"] == "speculative")
                & (pd.to_numeric(subset["draft_length"], errors="coerce") == draft_length)
            ]
            draft_label = str(draft_length)
        if part.empty:
            rows.append(f"| {method} | {draft_label} |  |  |  |  |")
            continue
        acc = part["acceptance_rate"].mean()
        ttft = part["ttft_s"].mean()
        tps = part["decode_tokens_per_s"].mean()
        match = part["matches_target_greedy"].mean()
        acc_s = "" if pd.isna(acc) else f"{acc:.4f}"
        rows.append(
            f"| {method} | {draft_label} | {acc_s} | {ttft:.4f} | {tps:.4f} | {match:.4f} |"
        )
    return "\n".join(rows)


def main() -> int:
    if not RAW_CSV_PATH.exists():
        print(
            f"No raw CSV at {RAW_CSV_PATH}. GPU numbers are still not measured. "
            "This script will not invent results.",
            file=sys.stderr,
        )
        return 1

    import pandas as pd

    frame = pd.read_csv(RAW_CSV_PATH)
    if frame.empty:
        print(f"{RAW_CSV_PATH} has no rows. Refusing to fill the writeup.", file=sys.stderr)
        return 1

    gpu = ""
    if "gpu_name" in frame.columns and not frame["gpu_name"].dropna().empty:
        gpu = str(frame["gpu_name"].dropna().iloc[0])
    meta_note = ""
    if RUN_META_PATH.exists():
        meta_note = RUN_META_PATH.read_text(encoding="utf-8")

    correctness_block = "Status: correctness CSV is missing.\n"
    if CORRECTNESS_CSV_PATH.exists():
        correctness = pd.read_csv(CORRECTNESS_CSV_PATH)
        lines = [
            "Status: measured on the GPU run.",
            "",
            "| prompt_id | draft_length | match |",
            "| --- | --- | --- |",
        ]
        for _, row in correctness.iterrows():
            lines.append(
                f"| {row['prompt_id']} | {row['draft_length']} | {row['match']} |"
            )
        correctness_block = "\n".join(lines) + "\n"

    text = f"""# Lab writeup: when speculative decoding helps

I did this as a semester experiment while learning inference, not as a product demo. The question I wanted to answer is practical: with a small draft model and a slightly larger target model, when does speculative decoding reduce decode latency, and when do rejected draft tokens make it slower than running the target alone?

These tables were filled from `{RAW_CSV_PATH.name}` after a real GPU run. GPU used: {gpu or "see run_meta.json"}.

## Setup

- Draft: `Qwen/Qwen2.5-0.5B-Instruct`
- Target: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: one GPU, float16. The Modal path requests a T4.
- Baseline: target-only greedy decoding
- Speculative path: Hugging Face assisted generation, constant draft length, greedy verification
- Draft lengths: 2, 4, 8
- Prompts: 20 factual, 20 reasoning, 20 short code, plus an awkward high-entropy code group in `prompts/`
- Metrics: acceptance rate, time to first token, decode tokens/sec, and whether speculative output matches target-only greedy output

## Method notes

Speculative decoding can cut latency only when the draft is cheap and often right. Each verify step can commit several tokens, but a rejected token throws away draft work. A longer draft helps when acceptance stays high. It hurts when the draft and target disagree, because the target still has to check the extra tokens.

I forced greedy decoding because Qwen's default generation config samples.

The awkward case is `awkward-01`: invent unique hash-like function names and use each once. That group is reported last.

## Correctness check

{correctness_block}

## Results

### Factual prompts

{_mean_table(frame, "factual")}

### Reasoning prompts

{_mean_table(frame, "reasoning")}

### Code prompts

{_mean_table(frame, "code")}

### Awkward case, reported last

{_mean_table(frame, "awkward")}

## Run metadata

```
{meta_note.strip()}
```

## Reading the measured table

- Speculation reduced decode latency on a group when speculative decode tokens/sec beat target-only greedy decoding.
- Rejected drafts made speculation slower when decode tokens/sec fell below the baseline, especially at longer draft lengths with lower acceptance.
- TTFT stays separate from decode rate, because the first token still waits on a draft-and-verify round.
"""
    WRITEUP_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {WRITEUP_PATH} from {RAW_CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
