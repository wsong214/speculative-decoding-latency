"""Check that speculative greedy decoding matches target-only greedy decoding."""

from __future__ import annotations

import csv
from pathlib import Path

from src.config import CORRECTNESS_CSV_PATH, DRAFT_LENGTHS, MAX_NEW_TOKENS
from src.decode import generate_hf_assisted, generate_target_greedy
from src.models import encode_prompt
from src.prompts import load_correctness_prompts


def token_lists_match(left: list[int], right: list[int]) -> bool:
    return left == right


def run_correctness_check(
    target,
    draft,
    tokenizer,
    draft_tokenizer,
    device,
    draft_lengths: tuple[int, ...] = DRAFT_LENGTHS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    output_path: Path = CORRECTNESS_CSV_PATH,
) -> list[dict]:
    rows = []
    prompts = load_correctness_prompts()
    for prompt in prompts:
        encoded = encode_prompt(tokenizer, prompt["text"], device)
        baseline = generate_target_greedy(target, tokenizer, encoded, max_new_tokens)
        for draft_length in draft_lengths:
            spec = generate_hf_assisted(
                target,
                draft,
                tokenizer,
                draft_tokenizer,
                encoded,
                max_new_tokens,
                draft_length,
            )
            matched = token_lists_match(baseline.token_ids, spec.token_ids)
            rows.append(
                {
                    "prompt_id": prompt["id"],
                    "group": prompt["group"],
                    "draft_length": draft_length,
                    "backend": spec.backend,
                    "match": matched,
                    "baseline_tokens": len(baseline.token_ids),
                    "spec_tokens": len(spec.token_ids),
                    "baseline_text": baseline.text,
                    "spec_text": spec.text,
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize_correctness(rows: list[dict]) -> str:
    n = len(rows)
    matched = sum(1 for row in rows if row["match"])
    lines = [
        f"Compared {n} speculative greedy runs against target-only greedy output.",
        f"Exact token matches: {matched}/{n}.",
    ]
    if matched != n:
        lines.append(
            "Hugging Face assisted greedy decoding is designed to follow the target "
            "model, but this backend does not give a hard guarantee on every GPU. "
            "float16 argmax ties and library details can produce a mismatch. "
            "The CSV records each comparison; do not treat a mismatch as a measured speedup."
        )
    else:
        lines.append(
            "On these prompts, speculative greedy output matched target-only greedy output."
        )
    return "\n".join(lines)
