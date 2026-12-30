"""Load the lab prompt files."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PROMPT_GROUPS, PROMPTS_PER_MAIN_GROUP, REPO_ROOT


def prompts_dir() -> Path:
    return REPO_ROOT / "prompts"


def load_group(group: str) -> list[dict]:
    path = prompts_dir() / f"{group}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a non-empty list of prompts")
    cleaned = []
    for row in rows:
        if "id" not in row or "text" not in row:
            raise ValueError(f"Each prompt in {path} needs id and text")
        cleaned.append({"id": row["id"], "group": group, "text": row["text"]})
    return cleaned


def load_all_prompts(include_awkward: bool = True) -> list[dict]:
    groups = list(PROMPT_GROUPS if include_awkward else PROMPT_GROUPS[:-1])
    prompts: list[dict] = []
    for group in groups:
        rows = load_group(group)
        if group != "awkward" and len(rows) < PROMPTS_PER_MAIN_GROUP:
            raise ValueError(
                f"{group} has {len(rows)} prompts; the lab asks for about "
                f"{PROMPTS_PER_MAIN_GROUP}"
            )
        prompts.extend(rows)
    return prompts


def load_correctness_prompts() -> list[dict]:
    """A few prompts from each group, used only for the greedy match check."""
    from src.config import CORRECTNESS_PROMPTS_PER_GROUP

    selected: list[dict] = []
    for group in PROMPT_GROUPS:
        selected.extend(load_group(group)[:CORRECTNESS_PROMPTS_PER_GROUP])
    return selected
