"""Actual tiny Transformers models exercise sharing, cache rollover, and restore."""

import unittest
from unittest.mock import patch

try:
    import torch
    from transformers import DynamicCache, Gemma4ForCausalLM, Gemma4TextConfig
    from src.gemma_eval import GemmaScorer
except ImportError:
    torch = None


def tiny_model():
    torch.manual_seed(13)
    config = Gemma4TextConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=128, global_head_dim=256,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=2, sliding_window=16,
        hidden_size_per_layer_input=16, vocab_size_per_layer_input=256,
        use_double_wide_mlp=True, final_logit_softcapping=30.0,
    )
    config._attn_implementation = "sdpa"
    return Gemma4ForCausalLM(config)


@unittest.skipIf(torch is None, "Gemma integration tests require requirements-gemma.txt")
class GemmaScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.scorer = GemmaScorer("tiny", "test", prefix_tokens=8, chunk_tokens=7,
                                  device="cpu", model=tiny_model())
        self.tokens = [3 + i % 250 for i in range(64)]

    def test_physical_geometry_and_excluded_weights(self):
        scorer = self.scorer
        self.assertEqual(scorer.kv_sources, (0, 1, 0, 1))
        self.assertEqual(scorer.kv_producer_layers, (0, 1))
        self.assertEqual(scorer.kv_costs, (2 * 128 * 15, 2 * 256 * 1023))
        self.assertEqual(len(scorer._linears[0]), 7)
        self.assertEqual(len(scorer._linears[2]), 5)
        self.assertGreater(scorer.w_costs[2], scorer.w_costs[0])
        embedding = scorer.model.model.embed_tokens.weight.detach().clone()
        scorer.apply_policy([4] * 4, [4] * 2)
        torch.testing.assert_close(embedding, scorer.model.model.embed_tokens.weight, rtol=0, atol=0)

    def test_native_cache_rollover_and_restore(self):
        with torch.inference_mode():
            self._check_native_cache_rollover_and_restore()

    def _check_native_cache_rollover_and_restore(self):
        scorer = self.scorer
        ids = torch.tensor([self.tokens])
        native = scorer._score_cached(ids, 8, 7, DynamicCache(config=scorer.config))
        cache = scorer._new_cache()
        hooked = scorer._score_cached(ids, 8, 7, cache)
        torch.testing.assert_close(native, hooked, rtol=0, atol=0)
        self.assertEqual(cache.updated_layers, {0, 1})
        self.assertEqual(cache.layers[0].keys.shape[-2], 15)
        self.assertEqual(cache.layers[1].keys.shape[-2], 63)
        original = {n: p.detach().clone() for n, p in scorer.model.named_parameters()}
        scorer.apply_policy([4, 8, 4, 8], [8, 4])
        first = scorer.score(self.tokens)
        self.assertEqual(first, scorer.score(self.tokens))
        self.assertEqual(first[1], 56)
        scorer.apply_policy([16] * 4, [16] * 2)
        for n, p in scorer.model.named_parameters():
            torch.testing.assert_close(original[n], p, rtol=0, atol=0)
        self.assertAlmostEqual(scorer.score(self.tokens)[0], native.double().sum().item(), places=6)

    def test_smoke_causality_and_long_context_oracle(self):
        scorer = GemmaScorer("tiny", "test", device="cpu", model=tiny_model())
        checks = scorer.smoke([3 + i % 250 for i in range(1024)])
        self.assertEqual(checks["long_native_cache_max_error"], 0)
        self.assertEqual(checks["same_shape_native_uncached_max_logit_error"], 0)
        self.assertEqual(checks["long_same_shape_native_uncached_max_logit_error"], 0)
        self.assertLessEqual(checks["long_uncached_max_error"], 0.10)
        self.assertTrue(checks["all4_causal_suffix_checked"])
        self.assertTrue(checks["mixed_causal_suffix_checked"])
        self.assertEqual(checks["long_scored_tokens"], 768)

    def test_bos_cache_budget_and_smoke_use_effective_lengths(self):
        scorer = GemmaScorer("tiny", "test", device="cpu", model=tiny_model(),
                            prefix_tokens=257, chunk_tokens=128, budget_sequence_tokens=1025)
        self.assertEqual(scorer.kv_costs, (2 * 128 * 15, 2 * 256 * 1024))
        self.assertEqual(scorer.geometry()["budget_sequence_tokens"], 1025)
        tokens = [scorer.config.bos_token_id, *[3 + i % 250 for i in range(1024)]]
        with patch.object(scorer, "_score_cached", wraps=scorer._score_cached) as score:
            checks = scorer.smoke(tokens)
        long_calls = [call for call in score.call_args_list if call.args[0].shape[1] == 1025]
        self.assertEqual(len(long_calls), 2)
        self.assertTrue(all(call.args[1:3] == (257, 128) for call in long_calls))
        self.assertEqual(checks["long_sequence_tokens"], 1025)
        self.assertEqual(checks["long_prefix_tokens"], 257)
        self.assertEqual(checks["long_chunk_tokens"], 128)
        self.assertEqual(checks["long_scored_tokens"], 768)
        self.assertEqual(checks["long_uncached_sample_positions"][0], 256)
        self.assertEqual(checks["long_uncached_sample_positions"][-1], 1023)
        self.assertEqual(checks["long_native_cache_max_error"], 0)
        self.assertEqual(checks["long_same_shape_native_uncached_max_logit_error"], 0)
        self.assertEqual(scorer.score(tokens)[1], 768)

    def test_missing_checkpoint_weights_fail_closed(self):
        model = tiny_model()
        with patch("src.gemma_eval.AutoConfig.from_pretrained", return_value=model.config), \
             patch("src.gemma_eval.Gemma4ForCausalLM.from_pretrained",
                   return_value=(model, {"missing_keys": ["model.embed_tokens.weight"]})):
            with self.assertRaisesRegex(RuntimeError, "Incomplete text checkpoint"):
                GemmaScorer("tiny", "test", device="cpu")

    def test_native_loader_rotary_buffers_keep_dtype_and_values(self):
        initial = tiny_model()
        loaded = Gemma4ForCausalLM.from_pretrained(
            None, config=initial.config, state_dict=initial.state_dict(),
            dtype=torch.bfloat16, use_kernels=False,
        )
        before = {n: b.clone() for n, b in loaded.named_buffers() if "inv_freq" in n}
        self.assertTrue(before)
        scorer = GemmaScorer("tiny", "test", device="cpu", model=loaded)
        after = dict(scorer.model.named_buffers())
        for name, expected in before.items():
            self.assertEqual(expected.dtype, torch.float32)
            self.assertEqual(after[name].dtype, torch.float32)
            torch.testing.assert_close(after[name], expected, rtol=0, atol=0)

    def test_rejects_already_rounded_rotary_buffers(self):
        with self.assertRaisesRegex(ValueError, "RoPE frequencies"):
            GemmaScorer("tiny", "test", device="cpu", model=tiny_model().bfloat16())


if __name__ == "__main__":
    unittest.main()
