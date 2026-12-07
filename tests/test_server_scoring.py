"""CPU regressions for output projection precision and the unchanged smoke gate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from scripts.run_interaction_diagnostic import attention_context, checked_smoke, precision_context
from src.qwen_eval import QuantizedDynamicCache
from src.server_scoring import FP32OutputHead, ServerQwenScorer


class ServerScoringTest(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def scorer(self, precision="fp32"):
        config = Qwen2Config(
            vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
        config._attn_implementation = "sdpa"
        return ServerQwenScorer("tiny-test", "synthetic", device="cpu",
                                model=Qwen2ForCausalLM(config).half(), logits_precision=precision)

    def test_projection_upcasts_before_rounding_and_keeps_original_weight(self):
        linear = torch.nn.Linear(2, 1, bias=False).half().requires_grad_(False)
        linear.weight.copy_(torch.tensor([[32.0, 1.0]], dtype=torch.float16))
        hidden = torch.tensor([[1.0, 0.01]], dtype=torch.float16)
        head = FP32OutputHead(linear)
        self.assertIs(head.weight, linear.weight)
        self.assertEqual(head.weight.dtype, torch.float16)
        actual = head(hidden)
        expected = torch.nn.functional.linear(hidden.float(), linear.weight.float())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertGreater((actual - linear(hidden).float()).abs().item(), 0.005)
        head.enabled = False
        torch.testing.assert_close(head(hidden), linear(hidden), rtol=0, atol=0)

    def test_tied_fp16_model_smoke_restore_and_production_768_targets(self):
        scorer = self.scorer()
        ids = [i % 128 for i in range(1024)]
        embedding = scorer.model.get_input_embeddings().weight
        self.assertIs(scorer.model.lm_head.weight, embedding)
        self.assertTrue(all(p.dtype == torch.float16 for p in scorer.model.parameters()))
        scorer.apply_policy((4, 8), (8, 4))
        with precision_context("stable"), attention_context("math"):
            checks = scorer.smoke(ids)
            self.assertEqual(tuple(scorer._w_bits), (4, 8))
            self.assertEqual(scorer._kv_bits, (8, 4))
            self.assertTrue(scorer.model.lm_head.enabled)
            self.assertEqual(checks["logits_projection_dtype"], "fp32")
            self.assertIn("native_fp16_uncached_vs_cached", checks["diagnostics"])
            self.assertLessEqual(checks["fp16_uncached_mae"], 0.005)
            nll, count = scorer.score(ids)
        self.assertEqual(count, 768)
        self.assertGreater(nll, 0)
        self.assertIs(scorer.model.lm_head.weight, embedding)
        self.assertEqual(scorer.environment()["logits_projection_dtype"], "fp32")

    def test_broken_custom_cache_still_fails_and_preserves_diagnostics(self):
        scorer = self.scorer()
        original = scorer._score_cached

        def corrupted(ids, prefix, chunk, cache):
            loss = original(ids, prefix, chunk, cache)
            return loss + 0.1 if isinstance(cache, QuantizedDynamicCache) else loss

        with TemporaryDirectory() as folder, patch.object(scorer, "_score_cached", side_effect=corrupted):
            with self.assertRaises(AssertionError):
                checked_smoke(scorer, list(range(24)), Path(folder), "run", "math")
            report = json.loads((Path(folder) / "smoke.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertIn("native_fp16_uncached_vs_cached", report["diagnostics"])
        self.assertTrue(scorer.model.lm_head.enabled)
        self.assertEqual(tuple(scorer._w_bits), (16, 16))

    def test_excess_nll_error_is_recorded_before_raising(self):
        scorer = self.scorer()
        with self.assertRaisesRegex(RuntimeError, "exceeds 0.005"):
            scorer._check_nll(torch.zeros(16), torch.full((16,), 0.00529819), "regression")
        report = scorer.smoke_diagnostics["regression"]
        self.assertEqual(report["token_count"], 16)
        self.assertGreater(report["mae"], 0.005)
        self.assertEqual(len(report["right_minus_left"]), 16)

    def test_fp16_mode_leaves_native_head_in_place(self):
        scorer = self.scorer("fp16")
        self.assertIsInstance(scorer.model.lm_head, torch.nn.Linear)
        self.assertEqual(scorer.environment()["logits_projection_dtype"], "fp16")


if __name__ == "__main__":
    unittest.main()
