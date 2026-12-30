#!/usr/bin/env python3
"""Launch the full lab on Modal, or fail clearly if Modal cannot run."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def modal_auth_blocker() -> str | None:
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    config = Path.home() / ".modal.toml"
    if token_id and token_secret:
        return None
    if config.exists():
        return None
    return (
        "Modal auth is missing. No MODAL_TOKEN_ID/MODAL_TOKEN_SECRET and no "
        f"{config}. Run `modal token new` or `modal token set`, then retry. "
        "GPU numbers are still not measured."
    )


def main() -> int:
    blocker = modal_auth_blocker()
    if blocker:
        print(blocker, file=sys.stderr)
        return 1
    modal_bin = shutil.which("modal")
    if modal_bin is None:
        print(
            "The modal CLI is not on PATH. Install it with `pip install modal`.",
            file=sys.stderr,
        )
        return 1
    result = subprocess.run(
        [modal_bin, "run", str(ROOT / "modal_lab.py")],
        cwd=ROOT,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
