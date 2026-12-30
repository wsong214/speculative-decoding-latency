"""CUDA-synchronized timers and a first-token streamer."""

from __future__ import annotations

import time

import torch
from transformers.generation.streamers import BaseStreamer


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class FirstTokenStreamer(BaseStreamer):
    """Records time to first generated token. generate() usually streams the prompt first."""

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.t0: float | None = None
        self.t_first: float | None = None
        self._saw_prompt = False

    def start(self) -> None:
        sync()
        self.t0 = time.perf_counter()
        self.t_first = None
        self._saw_prompt = False

    def put(self, value) -> None:
        if self.t_first is not None:
            return
        token_count = int(value.numel()) if hasattr(value, "numel") else len(value)
        # generate() streams the prompt tokens first, then new tokens.
        if not self._saw_prompt and token_count == self.prompt_len:
            self._saw_prompt = True
            return
        sync()
        self.t_first = time.perf_counter()

    def end(self) -> None:
        return

    def ttft_s(self) -> float | None:
        if self.t0 is None or self.t_first is None:
            return None
        return self.t_first - self.t0
