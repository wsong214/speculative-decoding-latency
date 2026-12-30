"""Run the latency sweep and write the raw CSV."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.config import (
    DRAFT_LENGTHS,
    DRAFT_MODEL_ID,
    DTYPE_NAME,
    MAX_NEW_TOKENS,
    RAW_CSV_PATH,
    TARGET_MODEL_ID,
    WARMUP_NEW_TOKENS,
)
from src.decode import generate_hf_assisted, generate_target_greedy, probe_vllm
from src.models import encode_prompt, gpu_name, load_models, require_cuda
from src.prompts import load_all_prompts

CSV_FIELDS = [
    "prompt_id",
    "group",
    "prompt",
    "method",
    "draft_length",
    "backend",
    "acceptance_rate",
    "proposed_tokens",
    "accepted_tokens",
    "ttft_s",
    "decode_tokens_per_s",
    "total_s",
    "new_tokens",
    "matches_target_greedy",
    "output_text",
    "gpu_name",
    "dtype",
    "target_model",
    "draft_model",
    "max_new_tokens",
]


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def _row(prompt, method, draft_length, result, matches, gpu):
    return {
        "prompt_id": prompt["id"],
        "group": prompt["group"],
        "prompt": prompt["text"],
        "method": method,
        "draft_length": "" if draft_length is None else draft_length,
        "backend": result.backend,
        "acceptance_rate": _fmt(result.acceptance_rate),
        "proposed_tokens": _fmt(result.proposed_tokens),
        "accepted_tokens": _fmt(result.accepted_tokens),
        "ttft_s": _fmt(result.ttft_s),
        "decode_tokens_per_s": _fmt(result.decode_tokens_per_s),
        "total_s": _fmt(result.total_s),
        "new_tokens": result.new_tokens,
        "matches_target_greedy": _fmt(matches),
        "output_text": result.text.replace("\n", "\\n"),
        "gpu_name": gpu,
        "dtype": DTYPE_NAME,
        "target_model": TARGET_MODEL_ID,
        "draft_model": DRAFT_MODEL_ID,
        "max_new_tokens": MAX_NEW_TOKENS,
    }


def choose_backend(prefer_vllm: bool) -> tuple[str, str]:
    """Pick the speculative backend that actually ran.

    Hugging Face assisted generation is the default. vLLM is used only when the
    caller asks for it and a short probe succeeds on this GPU.
    """
    if not prefer_vllm:
        return "hf_assisted", "Default backend: Hugging Face assisted generation."
    ok, message = probe_vllm()
    if ok:
        return "vllm", message
    return "hf_assisted", f"vLLM did not run; falling back to Hugging Face. {message}"


def warmup(target, draft, tokenizer, draft_tokenizer, device) -> None:
    encoded = encode_prompt(tokenizer, "Say hello.", device)
    generate_target_greedy(target, tokenizer, encoded, WARMUP_NEW_TOKENS)
    generate_hf_assisted(
        target,
        draft,
        tokenizer,
        draft_tokenizer,
        encoded,
        WARMUP_NEW_TOKENS,
        draft_length=2,
    )


def run_experiment(
    prefer_vllm: bool = False,
    raw_csv_path: Path = RAW_CSV_PATH,
    max_new_tokens: int = MAX_NEW_TOKENS,
    summary_csv_path: Path | None = None,
    run_meta_path: Path | None = None,
) -> Path:
    device = require_cuda()
    backend, backend_note = choose_backend(prefer_vllm)
    # Even if a vLLM probe succeeds, the recorded sweep stays on Hugging Face
    # assisted generation. That path is the one that exposes draft length,
    # acceptance counts, and a greedy match check in this repo.
    if backend == "vllm":
        backend = "hf_assisted"
        backend_note = (
            "vLLM speculative decoding started on this GPU, but the recorded "
            "sweep used Hugging Face assisted generation. " + backend_note
        )

    tokenizer, draft_tokenizer, target, draft = load_models(device)
    gpu = gpu_name()
    warmup(target, draft, tokenizer, draft_tokenizer, device)

    rows = []
    prompts = load_all_prompts(include_awkward=True)
    for prompt in prompts:
        encoded = encode_prompt(tokenizer, prompt["text"], device)
        baseline = generate_target_greedy(target, tokenizer, encoded, max_new_tokens)
        rows.append(_row(prompt, "target_greedy", None, baseline, True, gpu))
        for draft_length in DRAFT_LENGTHS:
            spec = generate_hf_assisted(
                target,
                draft,
                tokenizer,
                draft_tokenizer,
                encoded,
                max_new_tokens,
                draft_length,
            )
            matches = spec.token_ids == baseline.token_ids
            rows.append(_row(prompt, "speculative", draft_length, spec, matches, gpu))

    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_csv_path = summary_csv_path or raw_csv_path.with_name("summary.csv")
    run_meta_path = run_meta_path or raw_csv_path.with_name("run_meta.json")
    write_summary(rows, summary_csv_path)
    meta = {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu,
        "dtype": DTYPE_NAME,
        "backend": backend,
        "backend_note": backend_note,
        "target_model": TARGET_MODEL_ID,
        "draft_model": DRAFT_MODEL_ID,
        "draft_lengths": list(DRAFT_LENGTHS),
        "max_new_tokens": max_new_tokens,
        "n_rows": len(rows),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    run_meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return raw_csv_path


def write_summary(rows: list[dict], path: Path) -> None:
    """Mean metrics by group, method, and draft length. Empty until a real run."""
    import pandas as pd

    frame = pd.DataFrame(rows)
    numeric = ["acceptance_rate", "ttft_s", "decode_tokens_per_s", "total_s", "new_tokens"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["matches_target_greedy"] = frame["matches_target_greedy"].map(
        lambda value: str(value).lower() == "true"
    )
    grouped = (
        frame.groupby(["group", "method", "draft_length"], dropna=False)
        .agg(
            n=("prompt_id", "count"),
            acceptance_rate=("acceptance_rate", "mean"),
            ttft_s=("ttft_s", "mean"),
            decode_tokens_per_s=("decode_tokens_per_s", "mean"),
            total_s=("total_s", "mean"),
            match_rate=("matches_target_greedy", "mean"),
        )
        .reset_index()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(path, index=False)
