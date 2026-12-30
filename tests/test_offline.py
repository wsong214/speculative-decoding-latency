"""Checks that do not need a GPU or model weights."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import HF_TOKEN_ENV_NAMES, apply_hf_token_from_env
from src.prompts import load_all_prompts, load_group
from src.timing import FirstTokenStreamer, decode_tokens_per_s


class PromptFileTests(unittest.TestCase):
    def test_main_groups_have_twenty_prompts(self):
        for group in ("factual", "reasoning", "code"):
            rows = load_group(group)
            self.assertEqual(len(rows), 20, group)
            ids = [row["id"] for row in rows]
            self.assertEqual(len(ids), len(set(ids)))

    def test_awkward_case_is_present(self):
        rows = load_group("awkward")
        self.assertGreaterEqual(len(rows), 1)
        self.assertTrue(any(row["id"] == "awkward-01" for row in rows))

    def test_all_prompts_load(self):
        prompts = load_all_prompts(include_awkward=True)
        self.assertGreaterEqual(len(prompts), 60)


class PlotScriptTests(unittest.TestCase):
    def test_plot_fails_without_csv(self):
        missing = ROOT / "results" / "does_not_exist.csv"
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "plot_from_csv.py"), "--csv", str(missing)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = (result.stderr + result.stdout).lower()
        self.assertIn("fake", combined)

    def test_experiment_refuses_cpu(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_experiment.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = result.stderr + result.stdout
        self.assertIn("CUDA", combined)


class ModalAndFillTests(unittest.TestCase):
    def test_modal_app_requests_t4(self):
        text = (ROOT / "modal_lab.py").read_text(encoding="utf-8")
        self.assertIn('REQUESTED_GPU = "T4"', text)
        self.assertIn("gpu=REQUESTED_GPU", text)
        self.assertIn('HF_SECRET_NAME = "huggingface-secret"', text)
        self.assertIn("modal.Secret.from_name(HF_SECRET_NAME)", text)

    def test_assisted_generate_omits_assistant_tokenizer_for_shared_vocab(self):
        text = (ROOT / "src" / "decode.py").read_text(encoding="utf-8")
        self.assertIn('extra = {"assistant_model": draft}', text)
        self.assertNotIn('"assistant_tokenizer": draft_tokenizer,\n    }', text)

    def test_modal_wrapper_fails_without_auth(self):
        env = os.environ.copy()
        env.pop("MODAL_TOKEN_ID", None)
        env.pop("MODAL_TOKEN_SECRET", None)
        # The wrapper also accepts ~/.modal.toml. If that file exists on the
        # machine, skip this check rather than launching a paid GPU run.
        if (Path.home() / ".modal.toml").exists():
            self.skipTest("Modal config is present")
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_on_modal.py")],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = (result.stderr + result.stdout).lower()
        self.assertIn("not measured", combined)

    def test_fill_writeup_fails_without_csv(self):
        csv_path = ROOT / "results" / "raw_runs.csv"
        if csv_path.exists():
            self.skipTest("A real CSV is already present")
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "fill_writeup_from_csv.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        combined = (result.stderr + result.stdout).lower()
        self.assertIn("not measured", combined)


class HfTokenEnvTests(unittest.TestCase):
    def test_apply_hf_token_reads_usual_names_without_printing(self):
        self.assertEqual(
            HF_TOKEN_ENV_NAMES,
            ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"),
        )
        saved = {name: os.environ.get(name) for name in HF_TOKEN_ENV_NAMES}
        try:
            for name in HF_TOKEN_ENV_NAMES:
                os.environ.pop(name, None)
            os.environ["HUGGINGFACE_TOKEN"] = "test-token-not-a-real-secret"
            used = apply_hf_token_from_env(required=True)
            self.assertEqual(used, "HUGGINGFACE_TOKEN")
            self.assertEqual(os.environ["HF_TOKEN"], "test-token-not-a-real-secret")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            os.environ.pop("HF_TOKEN", None)
            if saved.get("HF_TOKEN"):
                os.environ["HF_TOKEN"] = saved["HF_TOKEN"]


class DecodeTimingTests(unittest.TestCase):
    def test_normal_decode_rate_uses_time_after_ttft(self):
        rate = decode_tokens_per_s(new_tokens=8, total_s=0.30, ttft_s=0.10, last_token_s=0.29)
        self.assertAlmostEqual(rate, 7 / 0.20)

    def test_one_burst_finish_does_not_invent_a_decode_rate(self):
        # Matches the broken factual-01 / factual-05 draft-8 rows: TTFT is
        # recorded when the only assisted round flushes every new token.
        rate = decode_tokens_per_s(
            new_tokens=8,
            total_s=0.259793,
            ttft_s=0.258852,
            last_token_s=0.258852,
        )
        self.assertIsNone(rate)

    def test_streamer_skips_prompt_and_records_first_and_last_new_token(self):
        streamer = FirstTokenStreamer(prompt_len=4)
        streamer.start()
        streamer.put([1, 2, 3, 4])
        self.assertIsNone(streamer.ttft_s())
        streamer.put([10, 11, 12])
        first = streamer.ttft_s()
        last = streamer.last_token_s()
        self.assertIsNotNone(first)
        self.assertEqual(first, last)
        self.assertEqual(streamer.new_tokens_streamed, 3)
        streamer.put([13])
        self.assertGreaterEqual(streamer.last_token_s(), first)
        self.assertEqual(streamer.new_tokens_streamed, 4)


class PromptJsonTests(unittest.TestCase):
    def test_prompt_files_are_json(self):
        for path in (ROOT / "prompts").glob("*.json"):
            with path.open(encoding="utf-8") as handle:
                json.load(handle)


if __name__ == "__main__":
    unittest.main()
