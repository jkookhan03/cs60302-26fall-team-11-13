"""Regression checks for the dataset, allocation, and scorer."""

import unittest
from unittest.mock import patch

from src.allocation import ALL4, parse_llm_candidates
from src.windows import iter_documents


class DataAndPolicyTest(unittest.TestCase):
    def test_document_boundary_and_invalid_llm_output(self):
        rows = ["", " = One = \n", "", " paragraph\n", " = = sub = = \n", "", " = Two = \n", "", " body\n"]
        docs = list(iter_documents(rows, "test"))
        self.assertEqual(len(docs), 2)
        self.assertIn("sub", docs[0][1])
        with self.assertRaises(ValueError):
            parse_llm_candidates('[{"w_swap":null,"kv_swap":null}]', ALL4)


class ScorerIntegrationTest(unittest.TestCase):
    def test_cache_forwards_old_and_new_transformers_metadata(self):
        try:
            import torch
            from transformers import Qwen2Config
        except ImportError:
            self.skipTest("PyTorch and Transformers are optional for local test runs.")
        from src.qwen_eval import QuantizedDynamicCache, qdq

        config = Qwen2Config(num_hidden_layers=1)
        cache = QuantizedDynamicCache(config, (4,))
        states = torch.linspace(-1, 1, 128).reshape(1, 1, 1, 128).half()
        metadata = {"cache_position": torch.tensor([0])}
        with patch("src.qwen_eval.DynamicCache.update", autospec=True) as update:
            cache.update(states, states, 0, metadata)
            args = update.call_args.args
            self.assertIs(args[0], cache)
            torch.testing.assert_close(args[1], qdq(states, 4), rtol=0, atol=0)
            torch.testing.assert_close(args[2], qdq(states, 4), rtol=0, atol=0)
            self.assertEqual(args[3], 0)
            self.assertIs(args[4], metadata)
            cache.update(states, states, 0, kwargs=metadata)
            self.assertIs(update.call_args.kwargs["kwargs"], metadata)
            cache.update(states, states, 0, cache_kwargs=metadata)
            self.assertIs(update.call_args.kwargs["cache_kwargs"], metadata)

    def test_tiny_fp16_qwen_cache_and_768_targets(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("PyTorch and Transformers are optional for local test runs.")
        from src.qwen_eval import QwenScorer

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen2Config(
            vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=2048,
        )
        config._attn_implementation = "sdpa"
        model = Qwen2ForCausalLM(config).half()
        evaluator = QwenScorer("tiny-test", "synthetic", 256, 128, device="cpu", model=model)
        ids = [i % 128 for i in range(1024)]
        checks = evaluator.smoke(ids)
        self.assertTrue(checks["w4_kv4_causal_suffix_checked"])
        self.assertTrue(checks["mixed_causal_suffix_checked"])
        evaluator.apply_policy((4, 8), (8, 4))
        loss, count = evaluator.score(ids)
        self.assertEqual(count, 768)
        self.assertGreater(loss, 0)
