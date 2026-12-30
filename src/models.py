"""Load the ungated Qwen2.5 draft and target models."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import DRAFT_MODEL_ID, TARGET_MODEL_ID


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This lab measures decode latency on one GPU. No CUDA device is "
            "visible, so the experiment will not run and will not invent timings."
        )
    return torch.device("cuda")


def gpu_name() -> str:
    if not torch.cuda.is_available():
        return "none"
    return torch.cuda.get_device_name(0)


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_draft_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(DRAFT_MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_causal_lm(model_id: str, device: torch.device):
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
    )
    model.to(device)
    model.eval()
    return model


def load_models(device: torch.device | None = None):
    device = device or require_cuda()
    tokenizer = load_tokenizer()
    draft_tokenizer = load_draft_tokenizer()
    target = _load_causal_lm(TARGET_MODEL_ID, device)
    draft = _load_causal_lm(DRAFT_MODEL_ID, device)
    return tokenizer, draft_tokenizer, target, draft


def encode_prompt(tokenizer, text: str, device: torch.device) -> dict:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": text},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(rendered, return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}


def greedy_kwargs(tokenizer, max_new_tokens: int) -> dict:
    """Override Qwen's default sampling config so both paths stay greedy."""
    eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    # Qwen chat models also treat <|endoftext|> as a stop token.
    extra = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    stop_ids = list(dict.fromkeys([*(eos_ids or []), extra]))
    return {
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "num_beams": 1,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": stop_ids,
        "use_cache": True,
    }
