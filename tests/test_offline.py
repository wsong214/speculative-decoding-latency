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

from src.prompts import load_all_prompts, load_group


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


class PromptJsonTests(unittest.TestCase):
    def test_prompt_files_are_json(self):
        for path in (ROOT / "prompts").glob("*.json"):
            with path.open(encoding="utf-8") as handle:
                json.load(handle)


if __name__ == "__main__":
    unittest.main()
