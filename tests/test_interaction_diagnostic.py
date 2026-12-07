"""Check diagnostic pairing, allocation construction, and checkpoint isolation."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.run_interaction_diagnostic import (
    AUDIT, FIELDS, attention_context, checked_smoke, load_checkpoint,
    main, numerical_settings, policies_for, precision_context, summarize,
)


class InteractionDiagnosticTest(unittest.TestCase):
    def setUp(self):
        lock = json.loads((AUDIT / "run-ab/core-policy-lock.json").read_text())
        self.policies = policies_for(lock, 1)

    def test_swaps_preserve_budgets_and_unchanged_axis(self):
        p = self.policies
        self.assertEqual(p["w_swap"].kv, p["independent"].kv)
        self.assertEqual(p["kv_swap"].w, p["independent"].w)
        self.assertEqual(p["w_swap"].w, p["joint"].w)
        self.assertEqual(p["kv_swap"].kv, p["joint"].kv)
        for policy in p.values():
            for bits in (policy.w, policy.kv):
                self.assertEqual((bits.count(4), bits.count(8)), (14, 14))

    def test_paired_contrasts_and_partial_sample_reporting(self):
        values = {"independent": [2, 3], "w_swap": [3, 4],
                  "kv_swap": [4, 5], "joint": [6, 8]}
        rows = {(label, str(i)): {"nll_sum": loss * 768}
                for label, losses in values.items() for i, loss in enumerate(losses)}
        result = summarize(rows, ["1", "0"], False)
        contrasts = result["contrasts"]
        self.assertEqual(contrasts["w_swap_effect"]["estimate"], 1)
        self.assertEqual(contrasts["kv_swap_effect"]["estimate"], 2)
        self.assertEqual(contrasts["joint_effect"]["estimate"], 4.5)
        self.assertEqual(contrasts["swap_interaction"]["document_differences"], [2, 1])
        self.assertNotIn("ci95", contrasts["swap_interaction"])

    def test_partial_checkpoint_and_environment_mismatch(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            row = dict(run_id="same-run", condition="independent",
                       policy=self.policies["independent"].key, window_id="doc1",
                       nll_sum=768, n_tokens=768, seconds=1)
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(len(load_checkpoint(path, "same-run", self.policies, ["doc1", "doc2"])), 1)
            with self.assertRaises(ValueError):
                load_checkpoint(path, "different-run", self.policies, ["doc1"])

    def test_failed_smoke_is_recorded_and_still_stops(self):
        class FailingScorer:
            def smoke(self, tokens):
                raise RuntimeError("FP16 uncached oracle: token NLL MAE 0.00568117 exceeds 0.005.")

        with TemporaryDirectory() as folder:
            output = Path(folder)
            with self.assertRaisesRegex(RuntimeError, "exceeds 0.005"):
                checked_smoke(FailingScorer(), [1, 2], output, "run", "math")
            report = json.loads((output / "smoke.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["run_id"], "run")
            self.assertEqual(report["sdpa_backend"], "math")

    def test_math_backend_scope_and_restoration_without_gpu_execution(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for offline tests.")
        original = numerical_settings()
        with attention_context("math"):
            active = numerical_settings()
            self.assertTrue(active["sdpa_math_enabled"])
            for key in ("sdpa_flash_enabled", "sdpa_mem_efficient_enabled", "sdpa_cudnn_enabled"):
                self.assertFalse(active[key])
        self.assertEqual(numerical_settings(), original)
        with attention_context("auto"):
            self.assertEqual(numerical_settings(), original)

    def test_stable_precision_restored_after_failure(self):
        import torch

        matmul = torch.backends.cuda.matmul
        # PyTorch backend attributes are descriptors; mock.patch cannot delete
        # them on exit. Save and restore their values explicitly.
        for owner, name in ((matmul, "allow_tf32"),
                            (matmul, "allow_fp16_reduced_precision_reduction"),
                            (torch.backends.cudnn, "allow_tf32")):
            self.addCleanup(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, True)
        with self.subTest("restore deliberately enabled reduced precision"):
            original = numerical_settings()
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with precision_context("stable"), attention_context("math"):
                    active = numerical_settings()
                    for key in ("matmul_allow_tf32", "cudnn_allow_tf32",
                                "matmul_allow_fp16_reduced_precision_reduction",
                                "sdpa_flash_enabled", "sdpa_mem_efficient_enabled",
                                "sdpa_cudnn_enabled"):
                        self.assertFalse(active[key])
                    self.assertTrue(active["sdpa_math_enabled"])
                    raise RuntimeError("intentional")
            self.assertEqual(numerical_settings(), original)
            with precision_context("legacy"):
                self.assertEqual(numerical_settings(), original)

    def test_default_cli_enters_stable_math_scope_without_running_gpu(self):
        original = numerical_settings()

        def inspect_run(args, uuid):
            self.assertEqual(uuid, "GPU-test")
            self.assertEqual((args.sdpa_backend, args.numerics), ("math", "stable"))
            self.assertEqual(args.logits_precision, "fp32")
            self.assertTrue(args.smoke_only)
            active = numerical_settings()
            self.assertFalse(active["matmul_allow_fp16_reduced_precision_reduction"])
            self.assertFalse(active["sdpa_flash_enabled"])
            self.assertTrue(active["sdpa_math_enabled"])

        with patch("sys.argv", ["runner", "--smoke-only"]), \
                patch("scripts.run_interaction_diagnostic.subprocess.check_output", return_value="GPU-test\n"), \
                patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-test"}), \
                patch("scripts.run_interaction_diagnostic.run_experiment", side_effect=inspect_run) as run:
            main()
        run.assert_called_once()
        self.assertEqual(numerical_settings(), original)

    def test_real_fp16_gate_remains_strict_in_stable_mode(self):
        import torch
        from src.qwen_eval import QwenScorer

        with precision_context("stable"), attention_context("math"):
            with self.assertRaisesRegex(RuntimeError, "exceeds 0.005"):
                QwenScorer._check_nll(torch.zeros(16), torch.full((16,), 0.00568117), "regression")
            self.assertAlmostEqual(
                QwenScorer._check_nll(torch.zeros(16), torch.full((16,), 0.001), "passing"),
                0.001,
            )


if __name__ == "__main__":
    unittest.main()
