"""Run the full speculative-decoding lab on a Modal GPU.

The function requests a T4. Modal currently offers T4, and both Qwen2.5
checkpoints fit on one T4 in float16.

This file launches an ephemeral Modal run. It does not deploy a public app.
"""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "speculative-decoding-lab"
REQUESTED_GPU = "T4"
REMOTE_ROOT = "/lab"
LOCAL_ROOT = Path(__file__).resolve().parent
HF_SECRET_NAME = "huggingface-secret"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.45.0",
        "accelerate>=0.33.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
    )
    .env({"MPLBACKEND": "Agg", "PYTHONPATH": REMOTE_ROOT})
    .add_local_dir(LOCAL_ROOT / "src", remote_path=f"{REMOTE_ROOT}/src")
    .add_local_dir(LOCAL_ROOT / "prompts", remote_path=f"{REMOTE_ROOT}/prompts")
    .add_local_dir(LOCAL_ROOT / "scripts", remote_path=f"{REMOTE_ROOT}/scripts")
)


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    timeout=2 * 60 * 60,
    memory=16384,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_full_lab() -> dict:
    """Correctness check, full sweep, CSV, and chart redraw on one Modal GPU."""
    import os
    import sys
    from pathlib import Path

    os.chdir(REMOTE_ROOT)
    if REMOTE_ROOT not in sys.path:
        sys.path.insert(0, REMOTE_ROOT)

    import torch

    from src.correctness import run_correctness_check, summarize_correctness
    from src.experiment import run_experiment
    from src.models import apply_hf_token_from_env, gpu_name, load_models, require_cuda

    if not torch.cuda.is_available():
        raise RuntimeError("Modal started the container without a CUDA GPU.")

    token_env = apply_hf_token_from_env(required=True)
    print(f"Hugging Face downloads will use the token from env var {token_env}.")

    out_dir = Path("/tmp/lab-results")
    fig_dir = Path("/tmp/lab-figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = require_cuda()
    tokenizer, draft_tokenizer, target, draft = load_models(device)
    correctness_path = out_dir / "correctness.csv"
    correctness_rows = run_correctness_check(
        target,
        draft,
        tokenizer,
        draft_tokenizer,
        device,
        output_path=correctness_path,
    )
    correctness_note = summarize_correctness(correctness_rows)

    raw_csv = out_dir / "raw_runs.csv"
    run_experiment(
        prefer_vllm=False,
        raw_csv_path=raw_csv,
        summary_csv_path=out_dir / "summary.csv",
        run_meta_path=out_dir / "run_meta.json",
    )

    sys.path.insert(0, f"{REMOTE_ROOT}/scripts")
    from plot_from_csv import load_runs, plot_runs

    figure_path = fig_dir / "decode_latency.png"
    plot_runs(load_runs(raw_csv), figure_path)

    meta_text = (out_dir / "run_meta.json").read_text(encoding="utf-8")
    return {
        "requested_gpu": REQUESTED_GPU,
        "actual_gpu": gpu_name(),
        "correctness_note": correctness_note,
        "raw_runs_csv": _read_bytes(raw_csv),
        "summary_csv": _read_bytes(out_dir / "summary.csv"),
        "correctness_csv": _read_bytes(correctness_path),
        "run_meta_json": meta_text.encode("utf-8"),
        "decode_latency_png": _read_bytes(figure_path),
    }


def _write_local_outputs(payload: dict) -> None:
    results = LOCAL_ROOT / "results"
    figures = LOCAL_ROOT / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (results / "raw_runs.csv").write_bytes(payload["raw_runs_csv"])
    (results / "summary.csv").write_bytes(payload["summary_csv"])
    (results / "correctness.csv").write_bytes(payload["correctness_csv"])
    (results / "run_meta.json").write_bytes(payload["run_meta_json"])
    (figures / "decode_latency.png").write_bytes(payload["decode_latency_png"])


@app.local_entrypoint()
def main() -> None:
    print(f"Requesting Modal GPU: {REQUESTED_GPU}")
    payload = run_full_lab.remote()
    _write_local_outputs(payload)
    print(f"Modal reported GPU: {payload['actual_gpu']}")
    print(payload["correctness_note"])
    print(f"Wrote {LOCAL_ROOT / 'results' / 'raw_runs.csv'}")
    print(f"Wrote {LOCAL_ROOT / 'figures' / 'decode_latency.png'}")
