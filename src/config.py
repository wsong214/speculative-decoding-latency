"""Shared settings for the semester speculative-decoding lab."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DRAFT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# T4 cards in Colab are Turing: float16 is the practical dtype.
# The checkpoints ship bfloat16 weights, which this lab does not use on a T4.
DTYPE_NAME = "float16"

DRAFT_LENGTHS = (2, 4, 8)
PROMPT_GROUPS = ("factual", "reasoning", "code", "awkward")
PROMPTS_PER_MAIN_GROUP = 20

MAX_NEW_TOKENS = 64
WARMUP_NEW_TOKENS = 8
CORRECTNESS_PROMPTS_PER_GROUP = 2

RAW_CSV_PATH = REPO_ROOT / "results" / "raw_runs.csv"
SUMMARY_CSV_PATH = REPO_ROOT / "results" / "summary.csv"
CORRECTNESS_CSV_PATH = REPO_ROOT / "results" / "correctness.csv"
RUN_META_PATH = REPO_ROOT / "results" / "run_meta.json"
FIGURE_PATH = REPO_ROOT / "figures" / "decode_latency.png"

SYSTEM_PROMPT = "You are a helpful assistant."
