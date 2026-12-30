"""Target-only greedy decoding and speculative decoding backends."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from src.acceptance import track_acceptance
from src.models import greedy_kwargs
from src.timing import FirstTokenStreamer, sync


@dataclass
class DecodeResult:
    token_ids: list[int]
    text: str
    new_tokens: int
    ttft_s: float | None
    total_s: float
    decode_tokens_per_s: float | None
    acceptance_rate: float | None
    proposed_tokens: int | None
    accepted_tokens: int | None
    backend: str


def _new_token_ids(output_ids: torch.Tensor, prompt_len: int) -> list[int]:
    return output_ids[0, prompt_len:].tolist()


def _decode_tokens_per_s(new_tokens: int, total_s: float, ttft_s: float | None) -> float | None:
    if new_tokens <= 1:
        return None
    decode_s = total_s if ttft_s is None else max(total_s - ttft_s, 1e-9)
    # Tokens after the first generated token, divided by time after TTFT.
    return (new_tokens - 1) / decode_s


def _run_generate(model, encoded, tokenizer, max_new_tokens: int, extra: dict | None = None) -> DecodeResult:
    prompt_len = int(encoded["input_ids"].shape[-1])
    streamer = FirstTokenStreamer(prompt_len)
    kwargs = greedy_kwargs(tokenizer, max_new_tokens)
    if extra:
        kwargs.update(extra)
    streamer.start()
    with torch.inference_mode():
        output = model.generate(**encoded, streamer=streamer, **kwargs)
    sync()
    total_s = time.perf_counter() - streamer.t0
    token_ids = _new_token_ids(output, prompt_len)
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    ttft_s = streamer.ttft_s()
    return DecodeResult(
        token_ids=token_ids,
        text=text,
        new_tokens=len(token_ids),
        ttft_s=ttft_s,
        total_s=total_s,
        decode_tokens_per_s=_decode_tokens_per_s(len(token_ids), total_s, ttft_s),
        acceptance_rate=None,
        proposed_tokens=None,
        accepted_tokens=None,
        backend="target_greedy",
    )


def generate_target_greedy(target, tokenizer, encoded, max_new_tokens: int) -> DecodeResult:
    result = _run_generate(target, encoded, tokenizer, max_new_tokens)
    result.backend = "hf_target_greedy"
    return result


def configure_draft_for_fixed_length(draft, draft_length: int) -> None:
    """Keep the draft length fixed so the sweep is actually 2, 4, and 8."""
    draft.generation_config.num_assistant_tokens = int(draft_length)
    draft.generation_config.num_assistant_tokens_schedule = "constant"
    # 0 disables the default confidence cutoff, which would otherwise shorten drafts.
    draft.generation_config.assistant_confidence_threshold = 0.0
    draft.generation_config.do_sample = False
    draft.generation_config.repetition_penalty = 1.0


def generate_hf_assisted(
    target,
    draft,
    tokenizer,
    draft_tokenizer,
    encoded,
    max_new_tokens: int,
    draft_length: int,
) -> DecodeResult:
    configure_draft_for_fixed_length(draft, draft_length)
    # Qwen2.5-0.5B and Qwen2.5-1.5B share a tokenizer. Current transformers
    # raises if assistant_tokenizer is passed for a same-tokenizer pair.
    extra = {"assistant_model": draft}
    if getattr(tokenizer, "vocab_size", None) != getattr(draft_tokenizer, "vocab_size", None):
        extra["tokenizer"] = tokenizer
        extra["assistant_tokenizer"] = draft_tokenizer
    with track_acceptance() as tracker:
        result = _run_generate(target, encoded, tokenizer, max_new_tokens, extra=extra)
    result.backend = "hf_assisted"
    result.proposed_tokens = tracker.proposed
    result.accepted_tokens = tracker.accepted
    result.acceptance_rate = tracker.acceptance_rate
    return result


def probe_vllm(draft_length: int = 4) -> tuple[bool, str]:
    """Return whether vLLM speculative decoding can start on this GPU.

    The lab uses vLLM only if this probe succeeds. Import failure, missing CUDA,
    or an engine error all count as "did not run."
    """
    try:
        import vllm  # noqa: F401
        from vllm import LLM, SamplingParams
    except Exception as exc:  # pragma: no cover - optional backend
        return False, f"vLLM import failed: {exc}"

    if not torch.cuda.is_available():
        return False, "vLLM probe skipped: no CUDA device"

    try:
        llm = LLM(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            dtype="float16",
            max_model_len=512,
            gpu_memory_utilization=0.45,
            speculative_config={
                "method": "draft_model",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "num_speculative_tokens": int(draft_length),
            },
        )
        outputs = llm.generate(
            ["Say hello in one short sentence."],
            SamplingParams(temperature=0.0, max_tokens=8),
        )
        text = outputs[0].outputs[0].text
        del llm
        torch.cuda.empty_cache()
        if not text:
            return False, "vLLM started but returned empty text"
        return True, "vLLM speculative decoding probe succeeded"
    except Exception as exc:  # pragma: no cover - hardware dependent
        return False, f"vLLM speculative decoding probe failed: {exc}"
