"""CUDA-synchronized timers and a first-token streamer."""

from __future__ import annotations

import time

import torch
from transformers.generation.streamers import BaseStreamer

# A T4 greedy step is tens of milliseconds. Assisted generation can flush every
# remaining token in the same streamer burst that sets TTFT, which leaves a
# sub-millisecond gap before generate() returns. That gap is not decode time.
MIN_DECODE_WINDOW_S = 0.01


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class FirstTokenStreamer(BaseStreamer):
    """Records time to first generated token. generate() usually streams the prompt first."""

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.t0: float | None = None
        self.t_first: float | None = None
        self.t_last: float | None = None
        self.new_tokens_streamed = 0
        self._saw_prompt = False

    def start(self) -> None:
        sync()
        self.t0 = time.perf_counter()
        self.t_first = None
        self.t_last = None
        self.new_tokens_streamed = 0
        self._saw_prompt = False

    def put(self, value) -> None:
        token_count = int(value.numel()) if hasattr(value, "numel") else len(value)
        # generate() streams the prompt tokens first, then new tokens.
        if not self._saw_prompt and token_count == self.prompt_len:
            self._saw_prompt = True
            return
        sync()
        now = time.perf_counter()
        if self.t_first is None:
            self.t_first = now
        self.t_last = now
        self.new_tokens_streamed += token_count

    def end(self) -> None:
        return

    def ttft_s(self) -> float | None:
        if self.t0 is None or self.t_first is None:
            return None
        return self.t_first - self.t0

    def last_token_s(self) -> float | None:
        if self.t0 is None or self.t_last is None:
            return None
        return self.t_last - self.t0


def decode_tokens_per_s(
    new_tokens: int,
    total_s: float,
    ttft_s: float | None,
    last_token_s: float | None = None,
) -> float | None:
    """Tokens after the first, divided by time after TTFT.

    Hugging Face assisted generation streams a whole verify round in one
    `streamer.put`. When that round also finishes the answer, TTFT lands at the
    end of generate() and `total_s - ttft_s` is only the flush. Returning None
    keeps that flush from being reported as thousands of tokens per second.
    """
    if new_tokens <= 1:
        return None
    if ttft_s is None:
        if total_s <= 0:
            return None
        return (new_tokens - 1) / total_s
    decode_s = total_s - ttft_s
    streamed_span_s = None if last_token_s is None else last_token_s - ttft_s
    if decode_s < MIN_DECODE_WINDOW_S:
        return None
    if streamed_span_s is not None and streamed_span_s < MIN_DECODE_WINDOW_S:
        return None
    return (new_tokens - 1) / decode_s
