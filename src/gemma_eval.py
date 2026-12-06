"""BF16 text-only Gemma scoring with QDQ on decoder linears and physical KV caches.

Embeddings, PLE, norms, and the tied LM head stay at BF16. A shared KV cache is
quantized once at its producer, before the unmodified Gemma attention consumes it.
"""

import platform
from time import monotonic

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, DynamicCache, Gemma3ForCausalLM, Gemma4ForCausalLM

from .qwen_eval import GROUP_SIZE, qdq


class GemmaQDQCache(DynamicCache):
    def __init__(self, config, bits, producer_layers):
        super().__init__(config=config)
        if len(bits) != len(producer_layers):
            raise ValueError("KV bit widths must index physical cache producers")
        self.producer_bits = dict(zip(producer_layers, bits, strict=True))
        self.updated_layers = set()

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx not in self.producer_bits:
            raise ValueError("A shared-cache consumer unexpectedly produced KV states")
        self.updated_layers.add(layer_idx)
        bits = self.producer_bits[layer_idx]
        return super().update(qdq(key_states, bits), qdq(value_states, bits), layer_idx, *args, **kwargs)


def decoder_linears(layer):
    """The same attention/MLP scope as Qwen, omitting nonexistent shared K/V."""
    result = []
    for prefix, module, names in (
        ("self_attn", layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
        ("mlp", layer.mlp, ("gate_proj", "up_proj", "down_proj")),
    ):
        for name in names:
            linear = getattr(module, name, None)
            if linear is not None:
                if not isinstance(linear, torch.nn.Linear) or linear.weight.shape[-1] % GROUP_SIZE:
                    raise ValueError(f"Unsupported QDQ matrix: {prefix}.{name}")
                result.append((f"{prefix}.{name}", linear))
    return tuple(result)


class GemmaScorer:
    def __init__(self, model_id, model_revision, prefix_tokens=256, chunk_tokens=128,
                 device="cuda", dtype="bfloat16", model=None, budget_sequence_tokens=1024):
        if dtype != "bfloat16":
            raise ValueError("This experiment locks Gemma computation to BF16")
        if prefix_tokens < 1 or chunk_tokens < 1:
            raise ValueError("Prefix and chunk sizes must be positive")
        if type(budget_sequence_tokens) is not int or budget_sequence_tokens <= prefix_tokens:
            raise ValueError("Budget sequence length must exceed the prefix")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required")
        self.loading_info = {}
        supplied_model = model is not None
        if model is None:
            outer = AutoConfig.from_pretrained(model_id, revision=model_revision)
            config = outer.get_text_config()
            classes = {"gemma4_text": Gemma4ForCausalLM, "gemma3_text": Gemma3ForCausalLM}
            if config.model_type not in classes:
                raise ValueError(f"Unsupported model type: {config.model_type}")
            # Official multimodal checkpoints prefix text weights with language_model.
            model, self.loading_info = classes[config.model_type].from_pretrained(
                model_id, revision=model_revision, config=config, dtype=torch.bfloat16,
                device_map=str(self.device), attn_implementation="sdpa", use_safetensors=True,
                use_kernels=False,
                key_mapping={r"^model\.language_model\.": "model.",
                             r"^language_model\.model\.": "model.",
                             r"^language_model\.lm_head\.": "lm_head."}, output_loading_info=True,
            )
            if self.loading_info.get("missing_keys") or self.loading_info.get("mismatched_keys"):
                raise RuntimeError(f"Incomplete text checkpoint load: {self.loading_info}")
        if supplied_model:
            # Test/injected models may have FP32 parameters. Cast parameters
            # alone: native Gemma keeps RoPE frequency buffers in FP32.
            for parameter in model.parameters():
                parameter.data = parameter.data.to(dtype=torch.bfloat16)
        self.model = model.to(device=self.device).eval().requires_grad_(False)
        self._rope_dtypes = {name: str(buffer.dtype) for name, buffer in self.model.named_buffers()
                             if "inv_freq" in name}
        if not self._rope_dtypes or any(dtype != "torch.float32" for dtype in self._rope_dtypes.values()):
            raise ValueError("Gemma RoPE frequencies must remain native FP32; reload fresh weights")
        self.config = self.model.config
        if self.config.model_type not in ("gemma4_text", "gemma3_text"):
            raise ValueError("Expected a Gemma text causal LM")
        if getattr(self.config, "attention_k_eq_v", False) or getattr(self.config, "enable_moe_block", False):
            raise ValueError("This protocol supports separate K/V dense E2B/E4B and Gemma3 only")
        self.model_id, self.model_revision = model_id, model_revision
        self.prefix_tokens, self.chunk_tokens = prefix_tokens, chunk_tokens
        self.budget_sequence_tokens = budget_sequence_tokens
        self._linears = [decoder_linears(layer) for layer in self.model.model.layers]
        self.n_layers = len(self._linears)
        self.w_costs = tuple(sum(module.weight.numel() for _, module in row) for row in self._linears)
        self._originals = {}
        self._w_bits = [16] * self.n_layers
        producers, sources, kv_costs, caches = [], [], [], []
        latest = {}
        for index, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            kind = self.config.layer_types[index]
            if getattr(attn, "is_kv_shared_layer", False):
                if kind not in latest:
                    raise ValueError("Shared cache has no producer of the same attention type")
                sources.append(latest[kind])
                continue
            unit = len(producers)
            producers.append(index)
            sources.append(unit)
            latest[kind] = unit
            head_dim = attn.head_dim
            kv_heads = attn.k_proj.out_features // head_dim
            # Logical retained states after scoring the effective input; tensor backing
            # storage can be larger because native sliding caches retain views.
            consumed = budget_sequence_tokens - 1
            retained = min(consumed, self.config.sliding_window - 1) if kind == "sliding_attention" else consumed
            kv_costs.append(2 * kv_heads * head_dim * retained)
            caches.append({"unit": unit, "producer_layer": index, "attention_type": kind,
                           "head_dim": head_dim, "kv_heads": kv_heads, "retained_tokens": retained})
        self.kv_producer_layers = tuple(producers)
        self.kv_sources, self.kv_costs = tuple(sources), tuple(kv_costs)
        self.n_kv_units = len(producers)
        self._kv_bits = (16,) * self.n_kv_units
        self._geometry = {
            "n_layers": self.n_layers, "n_kv_units": self.n_kv_units,
            "w_costs": list(self.w_costs), "kv_costs": list(self.kv_costs),
            "kv_sources": list(self.kv_sources), "kv_producer_layers": list(producers),
            "physical_caches": caches, "budget_sequence_tokens": budget_sequence_tokens,
            "kv_budget_scope": "logical retained KV scalars; not tensor backing-storage bytes",
            "w_scope": "decoder attention and MLP linear weights only",
            "excluded_weights": "embeddings, PLE and its projections, norms, tied LM head",
            "w_matrices": [[name for name, _ in row] for row in self._linears],
            "loaded_parameters": sum(p.numel() for p in self.model.parameters()),
        }

    def geometry(self):
        return self._geometry

    def environment(self):
        return {
            "model": self.model_id, "model_revision": self.model_revision,
            "python": platform.python_version(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "device_capability": list(torch.cuda.get_device_capability(self.device)) if self.device.type == "cuda" else None,
            "dtype": str(next(self.model.parameters()).dtype),
            "attention_backend": self.config._attn_implementation,
            "prefix_tokens": self.prefix_tokens, "chunk_tokens": self.chunk_tokens,
            "quant_group_size": GROUP_SIZE, "scale_dtype": "float16", "qdq_arithmetic": "float32",
            "text_only": True, "weight_cpu_backup": True,
            "hub_kernels": bool(getattr(self.model, "use_kernels", False)),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "rope_buffer_dtypes": self._rope_dtypes,
        }

    def runtime_stats(self):
        if self.device.type != "cuda":
            return dict(peak_allocated_mib=None, peak_reserved_mib=None, free_mib=None, total_mib=None)
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        peak_reserved = torch.cuda.max_memory_reserved(self.device)
        return {"peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
                "peak_reserved_mib": peak_reserved / 2**20,
                "free_mib": free / 2**20, "total_mib": total / 2**20,
                "current_reserved_mib": reserved / 2**20,
                "estimated_min_free_mib": (free - max(0, peak_reserved - reserved)) / 2**20}

    @torch.inference_mode()
    def apply_policy(self, w_bits, kv_bits):
        w_bits, kv_bits = tuple(w_bits), tuple(kv_bits)
        if len(w_bits) != self.n_layers or len(kv_bits) != self.n_kv_units:
            raise ValueError("Policy lengths do not match model geometry")
        if any(type(bit) is not int or bit not in (4, 8, 16) for bit in (*w_bits, *kv_bits)):
            raise ValueError("Supported precision values are 4, 8 and 16")
        for index, bits in enumerate(w_bits):
            if self._w_bits[index] == bits:
                continue
            linears = self._linears[index]
            if index not in self._originals:
                self._originals[index] = tuple(module.weight.detach().to("cpu", copy=True) for _, module in linears)
            self._w_bits[index] = None
            for (_, module), original in zip(linears, self._originals[index], strict=True):
                module.weight.copy_(original if bits == 16 else qdq(original.to(self.device), bits))
            self._w_bits[index] = bits
        self._kv_bits = kv_bits

    def _new_cache(self):
        return GemmaQDQCache(self.config, self._kv_bits, self.kv_producer_layers)

    def _score_cached(self, ids, prefix, chunk, cache):
        output = self.model(input_ids=ids[:, :prefix], cache=cache, use_cache=True, logits_to_keep=1)
        losses = [F.cross_entropy(output.logits[0].float(), ids[0, prefix:prefix + 1], reduction="none")]
        for start in range(prefix, ids.shape[1] - 1, chunk):
            stop = min(start + chunk, ids.shape[1] - 1)
            output = self.model(input_ids=ids[:, start:stop], cache=cache, use_cache=True, logits_to_keep=0)
            losses.append(F.cross_entropy(output.logits[0].float(), ids[0, start + 1:stop + 1], reduction="none"))
        result = torch.cat(losses)
        if result.numel() != ids.shape[1] - prefix or cache.get_seq_length() != ids.shape[1] - 1:
            raise RuntimeError("Scored targets or cache length differ from the protocol")
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Nonfinite token losses")
        return result

    @torch.inference_mode()
    def score(self, token_ids):
        if len(token_ids) <= self.prefix_tokens or None in self._w_bits:
            raise ValueError("Incomplete window or dirty weight policy")
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device).reshape(1, -1)
        losses = self._score_cached(ids, self.prefix_tokens, self.chunk_tokens, self._new_cache())
        return losses.double().sum().item(), losses.numel()

    @torch.inference_mode()
    def smoke(self, token_ids):
        """Compare native/cache paths, sharing, causality, and exact restoration."""
        if len(token_ids) < 16:
            raise ValueError("Smoke checks need at least 16 tokens")
        ids = torch.as_tensor(token_ids[:32], dtype=torch.long, device=self.device).reshape(1, -1)
        prefix, chunk = 8, 7
        full_w, full_kv = (16,) * self.n_layers, (16,) * self.n_kv_units
        saved = tuple(self._w_bits), self._kv_bits
        checks = {}
        started = monotonic()
        try:
            self.apply_policy(full_w, full_kv)
            native = self._score_cached(ids, prefix, chunk, DynamicCache(config=self.config))
            hooked_cache = self._new_cache()
            hooked = self._score_cached(ids, prefix, chunk, hooked_cache)
            torch.testing.assert_close(native, hooked, rtol=0, atol=1e-6)
            if hooked_cache.updated_layers != set(self.kv_producer_layers):
                raise RuntimeError("Physical producer coverage differs")
            checks["native_cache_max_error"] = (native - hooked).abs().max().item()
            checks["updated_producer_layers"] = sorted(hooked_cache.updated_layers)
            logits = self.model(input_ids=ids[:, :-1], use_cache=False).logits
            oracle = F.cross_entropy(logits[0, prefix - 1:].float(), ids[0, prefix:], reduction="none")
            checks["bf16_uncached_mae"] = (oracle - hooked).abs().mean().item()
            if not torch.isfinite(oracle).all():
                raise RuntimeError("Nonfinite uncached BF16 oracle")
            # BF16 GEMMs/attention vary with sequence shape. Validate cache
            # semantics with identical shapes; record cross-shape drift rather
            # than imposing an FP16-like tolerance on a BF16 computation.
            cache_logits = self.model(input_ids=ids[:, :-1], cache=DynamicCache(config=self.config),
                                      use_cache=True).logits
            torch.testing.assert_close(logits, cache_logits, rtol=0, atol=1e-6)
            checks["same_shape_native_uncached_max_logit_error"] = (logits-cache_logits).abs().max().item()
            checks["cross_shape_bf16_errors_are_diagnostic"] = True
            del logits, oracle, cache_logits
            if len(token_ids) > self.prefix_tokens:
                long_ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device).reshape(1, -1)
                native_long = self._score_cached(long_ids, self.prefix_tokens, self.chunk_tokens,
                                                 DynamicCache(config=self.config))
                hooked_long = self._score_cached(long_ids, self.prefix_tokens, self.chunk_tokens, self._new_cache())
                torch.testing.assert_close(native_long, hooked_long, rtol=0, atol=1e-6)
                first_position = self.prefix_tokens - 1
                boundary = self.config.sliding_window
                positions = torch.tensor(sorted({position for position in (
                    first_position, boundary - 2, boundary - 1, boundary,
                    self.prefix_tokens + 3 * self.chunk_tokens - 1, len(token_ids) - 2,
                ) if first_position <= position < len(token_ids) - 1}), device=self.device)
                logits = self.model(input_ids=long_ids[:, :-1], use_cache=False,
                                    logits_to_keep=positions).logits
                oracle = F.cross_entropy(logits[0].float(), long_ids[0, positions + 1], reduction="none")
                errors = (oracle - native_long[positions - first_position]).abs()
                if not torch.isfinite(oracle).all():
                    raise RuntimeError("Nonfinite long-context BF16 oracle")
                cache_logits = self.model(input_ids=long_ids[:, :-1],
                    cache=DynamicCache(config=self.config), use_cache=True, logits_to_keep=positions).logits
                torch.testing.assert_close(logits, cache_logits, rtol=0, atol=1e-6)
                checks["long_same_shape_native_uncached_max_logit_error"] = (logits-cache_logits).abs().max().item()
                checks["long_native_cache_max_error"] = (native_long - hooked_long).abs().max().item()
                checks["long_uncached_sample_positions"] = positions.tolist()
                checks["long_uncached_max_error"] = errors.max().item()
                checks["long_sequence_tokens"] = len(token_ids)
                checks["long_prefix_tokens"] = self.prefix_tokens
                checks["long_chunk_tokens"] = self.chunk_tokens
                checks["long_scored_tokens"] = native_long.numel()
                del logits, oracle, long_ids, cache_logits
            for label, w, kv in (
                ("all4", (4,) * self.n_layers, (4,) * self.n_kv_units),
                ("mixed", tuple(4 if i % 2 else 8 for i in range(self.n_layers)),
                 tuple(8 if i % 2 else 4 for i in range(self.n_kv_units))),
            ):
                self.apply_policy(w, kv)
                batched = self._score_cached(ids, prefix, chunk, self._new_cache())
                repeated = self._score_cached(ids, prefix, chunk, self._new_cache())
                torch.testing.assert_close(batched, repeated, rtol=0, atol=1e-6)
                altered = ids.clone()
                change_at = prefix + chunk - 1
                altered[:, change_at:] = (altered[:, change_at:] + 1) % self.config.vocab_size
                future = self._score_cached(altered, prefix, chunk, self._new_cache())
                torch.testing.assert_close(batched[:change_at-prefix], future[:change_at-prefix], rtol=0, atol=1e-6)
                serial = self._score_cached(ids, prefix, 1, self._new_cache())
                checks[f"{label}_serial_chunk_mae"] = (serial - batched).abs().mean().item()
                checks[f"{label}_fixed_chunk_repeat_max_error"] = (batched - repeated).abs().max().item()
                checks[f"{label}_causal_suffix_checked"] = True
            self.apply_policy(full_w, full_kv)
            restored = self._score_cached(ids, prefix, chunk, self._new_cache())
            torch.testing.assert_close(hooked, restored, rtol=0, atol=1e-6)
            checks["bf16_weight_restore_max_error"] = (restored - hooked).abs().max().item()
        finally:
            self.apply_policy(*saved)
        checks.update(elapsed_seconds=monotonic()-started, smoke_tokens=ids.shape[1], **self.runtime_stats())
        return checks
