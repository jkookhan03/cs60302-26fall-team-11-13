"""CPU regression checks for Llama W/KV quantization and cache scoring."""

import unittest
from unittest.mock import patch


class LlamaScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError as exc:
            raise unittest.SkipTest("PyTorch and Transformers are optional for local test runs.") from exc

        cls.torch = torch
        cls.config_cls = LlamaConfig
        cls.model_cls = LlamaForCausalLM
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.old_threads)

    def make_scorer(self, prefix=8, chunk=7):
        import torch

        from src.qwen_eval import QwenScorer

        torch.manual_seed(42)
        config = self.config_cls(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=64,
            tie_word_embeddings=True,
            attention_bias=True,
            mlp_bias=True,
        )
        config._attn_implementation = "sdpa"
        model = self.model_cls(config).half()
        scorer = QwenScorer("tiny-llama", "synthetic", prefix, chunk, device="cpu", model=model)
        return scorer

    def test_qdq_uses_separate_head_sized_groups_and_preserves_fp16(self):
        import torch

        from src.qwen_eval import qdq

        source = torch.zeros((1, 2, 1, 64), dtype=torch.float16)
        source[:, 0, :, 0] = 1.0
        source[:, 0, :, 1] = 3 / 7
        source[:, 1, :, 0] = 10.0
        source[:, 1, :, 1] = 30 / 7
        quantized = qdq(source, 4, group_size=64)
        self.assertEqual(quantized.shape, source.shape)
        self.assertEqual(quantized.dtype, torch.float16)
        self.assertEqual(quantized[0, 0, 0, 1].item(), torch.tensor(3 / 7, dtype=torch.float16).item())
        self.assertEqual(quantized[0, 1, 0, 1].item(), torch.tensor(30 / 7, dtype=torch.float16).item())
        self.assertIs(qdq(source, 16, group_size=64), source)

        zeros = qdq(torch.zeros((2, 128), dtype=torch.float16), 4, group_size=128)
        self.assertTrue(torch.isfinite(zeros).all())
        self.assertEqual(torch.count_nonzero(zeros).item(), 0)
        extreme = torch.tensor([[65504.0] + [0.0] * 127], dtype=torch.float16)
        restored = qdq(extreme, 8, group_size=128)
        self.assertTrue(torch.isfinite(restored).all())
        self.assertLessEqual(restored.abs().max().item(), 65504.0)

    def test_cache_quantizes_post_rope_kv_and_append_keeps_prior_states(self):
        import torch
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        from src.qwen_eval import QuantizedDynamicCache, qdq

        scorer = self.make_scorer()
        config = scorer.model.config
        cache = QuantizedDynamicCache(config, (4, 16))
        ids = torch.arange(16).remainder(config.vocab_size).reshape(1, -1)
        captured = []
        update = cache.update

        def recording_update(key_states, value_states, layer_idx, cache_kwargs=None):
            captured.append((key_states.detach().clone(), value_states.detach().clone(), layer_idx))
            return update(key_states, value_states, layer_idx, cache_kwargs)

        with patch.object(cache, "update", side_effect=recording_update):
            scorer.model(input_ids=ids[:, :8], past_key_values=cache, use_cache=True)
            first_key = cache.layers[0].keys.clone()
            first_value = cache.layers[0].values.clone()
            scorer.model(input_ids=ids[:, 8:12], past_key_values=cache, use_cache=True)

        self.assertEqual(len(captured), 4)
        first_k, first_v, layer = captured[0]
        self.assertEqual(layer, 0)
        self.assertEqual(tuple(first_k.shape), (1, 1, 8, 64))
        torch.testing.assert_close(cache.layers[0].keys[:, :, :8], first_key, rtol=0, atol=0)
        torch.testing.assert_close(cache.layers[0].values[:, :, :8], first_value, rtol=0, atol=0)
        torch.testing.assert_close(cache.layers[0].keys[:, :, 8:], qdq(captured[2][0], 4, 64), rtol=0, atol=0)
        torch.testing.assert_close(cache.layers[0].values[:, :, 8:], qdq(captured[2][1], 4, 64), rtol=0, atol=0)

        # Independently recreate layer zero's projected key and RoPE transform.
        with torch.inference_mode():
            hidden = scorer.model.model.embed_tokens(ids[:, :8])
            layer0 = scorer.model.model.layers[0]
            attention = layer0.self_attn
            shape = (*hidden.shape[:-1], -1, attention.head_dim)
            hidden = layer0.input_layernorm(hidden)
            raw_key = attention.k_proj(hidden).view(shape).transpose(1, 2)
            position_ids = torch.arange(8).unsqueeze(0)
            cos, sin = scorer.model.model.rotary_emb(hidden, position_ids)
            _, rotated_key = apply_rotary_pos_emb(raw_key, raw_key, cos, sin)
        torch.testing.assert_close(first_k, rotated_key, rtol=0, atol=0)
        torch.testing.assert_close(first_key, qdq(rotated_key, 4, 64), rtol=0, atol=0)

    def test_weight_restore_tied_embeddings_scoring_and_causality(self):
        import torch

        scorer = self.make_scorer(prefix=8, chunk=7)
        model = scorer.model
        ids = torch.arange(32).remainder(model.config.vocab_size).tolist()
        original = [tuple(linear.weight.detach().clone() for linear in layer) for layer in scorer._linears]
        embedding = model.get_input_embeddings().weight
        head = model.get_output_embeddings().weight
        self.assertEqual(embedding.data_ptr(), head.data_ptr())
        embedding_before = embedding.detach().clone()
        norms_before = [layer.input_layernorm.weight.detach().clone() for layer in model.model.layers]
        biases_before = [linear.bias.detach().clone() for layer in scorer._linears for linear in layer]

        scorer.apply_policy((4, 8), (4, 8))
        for layer_index in range(2):
            for linear, weight in zip(scorer._linears[layer_index], original[layer_index]):
                bits = (4, 8)[layer_index]
                from src.qwen_eval import qdq
                torch.testing.assert_close(linear.weight, qdq(weight, bits), rtol=0, atol=0)
        self.assertTrue(torch.equal(embedding, embedding_before))
        for linear, before in zip((linear for layer in scorer._linears for linear in layer), biases_before):
            torch.testing.assert_close(linear.bias, before, rtol=0, atol=0)
        self.assertEqual(embedding.data_ptr(), head.data_ptr())
        for layer, before in zip(model.model.layers, norms_before):
            torch.testing.assert_close(layer.input_layernorm.weight, before, rtol=0, atol=0)

        scorer.apply_policy((8, 4), (8, 4))
        for layer_index in range(2):
            for linear, weight in zip(scorer._linears[layer_index], original[layer_index]):
                bits = (8, 4)[layer_index]
                torch.testing.assert_close(linear.weight, qdq(weight, bits), rtol=0, atol=0)
        scorer.apply_policy((16, 16), (16, 16))
        for layer_index in range(2):
            for linear, weight in zip(scorer._linears[layer_index], original[layer_index]):
                torch.testing.assert_close(linear.weight, weight, rtol=0, atol=0)

        nll_sum, count = scorer.score(ids)
        self.assertEqual(count, 24)
        self.assertGreater(nll_sum, 0)
        long_scorer = self.make_scorer(prefix=256, chunk=128)
        long_sum, long_count = long_scorer.score([index % model.config.vocab_size for index in range(1024)])
        self.assertEqual(long_count, 768)
        self.assertGreater(long_sum, 0)
        full = (16, 16)
        scorer.apply_policy(full, full)
        input_ids = torch.tensor(ids).reshape(1, -1)
        prefix, chunk = 8, 7
        base = scorer._score_cached(input_ids, prefix, chunk, None)
        repeat = scorer._score_cached(input_ids, prefix, chunk, None)
        torch.testing.assert_close(base, repeat, rtol=0, atol=1e-6)
        changed = input_ids.clone()
        changed[:, 22:] = (changed[:, 22:] + 1) % model.config.vocab_size
        perturbed = scorer._score_cached(changed, prefix, chunk, None)
        torch.testing.assert_close(perturbed[:14], base[:14], rtol=0, atol=1e-6)

    def test_shared_scorer_smoke(self):
        scorer = self.make_scorer()
        metrics = scorer.smoke(list(range(32)))
        self.assertTrue(metrics["cache_qdq_and_append"])
        self.assertTrue(metrics["w4_kv4_causal_suffix_checked"])
        self.assertTrue(metrics["mixed_causal_suffix_checked"])
        self.assertEqual(metrics["fp16_repeat_max_error"], 0)


if __name__ == "__main__":
    unittest.main()
