"""A common FP16 Qwen/Llama scorer with layerwise weight and live KV QDQ."""

from collections.abc import Sequence
import platform
from time import monotonic

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, DynamicCache

from .model_config import QWEN


GROUP_SIZE = QWEN.weight_group_size
SUPPORTED_BITS = (4, 8, 16)
SMOKE_NLL_ATOL = 0.005


def qdq(tensor: torch.Tensor, bits: int, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Use one FP16 step per group, but round and reconstruct in FP32."""
    if bits == 16:
        return tensor
    if bits not in (4, 8):
        raise ValueError(f"Unsupported QDQ bit width: {bits}")
    if tensor.shape[-1] % group_size:
        raise ValueError(f"QDQ expects groups of {group_size} on the last axis")

    qmax = (1 << (bits - 1)) - 1
    grouped = tensor.reshape(*tensor.shape[:-1], -1, group_size)
    values = grouped.to(dtype=torch.float32, copy=True)
    magnitude = values.abs().amax(dim=-1, keepdim=True)
    step = (magnitude / qmax).to(torch.float16).float()
    # Clamp to the smallest positive FP16 subnormal so nonzero groups never divide by zero.
    step = torch.where(magnitude == 0, 1.0, step.clamp_min(2.0 ** -24))
    values.div_(step).round_().clamp_(-qmax, qmax).mul_(step)
    if tensor.dtype == torch.float16:
        half_max = torch.finfo(torch.float16).max
        values.clamp_(-half_max, half_max)
    return values.reshape_as(tensor).to(tensor.dtype)


class QuantizedDynamicCache(DynamicCache):
    """QDQ the newly projected states before appending them to a normal cache."""

    def __init__(self, config, bits: Sequence[int]):
        super().__init__(config=config)
        self.bits = tuple(bits)
        self.group_size = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        if len(self.bits) != config.num_hidden_layers:
            raise ValueError("KV policy layer count does not match the model.")

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        bits = self.bits[layer_idx]
        return super().update(
            qdq(key_states, bits, self.group_size), qdq(value_states, bits, self.group_size), layer_idx, cache_kwargs
        )


def _decoder_linears(layer):
    return (
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.mlp.gate_proj,
        layer.mlp.up_proj,
        layer.mlp.down_proj,
    )


def _token_nll(logits, targets):
    return F.cross_entropy(
        logits[0].float(), targets[0], reduction="none"
    )


class QwenScorer:
    """Run the same teacher-forced scoring path for every policy and document."""

    def __init__(
        self,
        model_id: str,
        model_revision: str,
        prefix_tokens: int = 256,
        chunk_tokens: int = 128,
        device: str = "cuda",
        model=None,
        model_spec=None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES in your terminal.")
        if prefix_tokens < 1 or chunk_tokens < 1:
            raise ValueError("Prefix and chunk lengths must be positive.")
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                model_spec.source if model_spec else model_id,
                revision=model_revision,
                local_files_only=model_spec.local_files_only if model_spec else False,
                dtype=torch.float16,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
        self.model = model.to(self.device).eval().requires_grad_(False)
        if self.model.config.model_type not in {"qwen2", "llama"}:
            raise ValueError("This scorer expects the Qwen2 or Llama decoder architecture.")
        if model_spec:
            model_spec.validate_config(self.model.config)
            if len(self.model.model.layers) != model_spec.n_layers:
                raise ValueError("Loaded decoder layer count differs from the model configuration.")
        self.model_spec = model_spec
        self.kv_group_size = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        self.model_id = model_id
        self.model_revision = model_revision
        self.prefix_tokens = prefix_tokens
        self.chunk_tokens = chunk_tokens
        self._linears = [_decoder_linears(layer) for layer in self.model.model.layers]
        self.n_layers = len(self._linears)
        if self.model.config.tie_word_embeddings and (
            self.model.get_input_embeddings().weight.data_ptr() != self.model.get_output_embeddings().weight.data_ptr()
        ):
            raise ValueError("The loaded model's embedding and LM head are unexpectedly untied.")
        if any(linear.weight.shape[-1] % GROUP_SIZE for layer in self._linears for linear in layer):
            raise ValueError("Decoder weights must support the original 128-element grouping.")
        self._originals = {}
        self._w_bits = [16] * self.n_layers
        self._kv_bits = (16,) * self.n_layers

    def environment(self) -> dict:
        dtype = self.model.get_input_embeddings().weight.dtype
        details = {
            "model": self.model_id,
            "model_revision": self.model_revision,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "gpu": None,
            "device_capability": None,
            "dtype": str(dtype),
            "attention_backend": self.model.config._attn_implementation,
            "prefix_tokens": self.prefix_tokens,
            "chunk_tokens": self.chunk_tokens,
            "quant_group_size": GROUP_SIZE,
            "weight_group_size": GROUP_SIZE,
            "kv_group_size": self.kv_group_size,
            "model_configuration": self.model.config.to_dict(),
        }
        if self.device.type == "cuda":
            details["gpu"] = torch.cuda.get_device_name(self.device)
            details["device_capability"] = list(torch.cuda.get_device_capability(self.device))
        return details

    def runtime_stats(self) -> dict:
        if self.device.type != "cuda":
            return {"peak_allocated_mib": None, "peak_reserved_mib": None}
        return {
            "peak_allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20,
        }

    def _check_bits(self, bits: Sequence[int]) -> tuple[int, ...]:
        values = tuple(bits)
        if len(values) != self.n_layers or any(
            type(bit) is not int or bit not in SUPPORTED_BITS for bit in values
        ):
            raise ValueError(f"Expected {self.n_layers} bit widths from {SUPPORTED_BITS}.")
        return values

    @torch.inference_mode()
    def apply_policy(self, w_bits: Sequence[int], kv_bits: Sequence[int]) -> None:
        w_bits = self._check_bits(w_bits)
        kv_bits = self._check_bits(kv_bits)
        for index, bits in enumerate(w_bits):
            if self._w_bits[index] == bits:
                continue
            linears = self._linears[index]
            if index not in self._originals:
                self._originals[index] = tuple(
                    linear.weight.detach().to(device="cpu", copy=True) for linear in linears
                )
            # If a switch fails midway, mark this layer dirty so retry reloads every matrix.
            self._w_bits[index] = None
            for linear, original in zip(linears, self._originals[index], strict=True):
                if bits == 16:
                    linear.weight.copy_(original)
                else:
                    linear.weight.copy_(qdq(original.to(self.device), bits))
            self._w_bits[index] = bits
        self._kv_bits = kv_bits

    def _score_cached(self, ids, prefix, chunk, cache):
        output = self.model(
            input_ids=ids[:, :prefix],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        losses = [_token_nll(output.logits, ids[:, prefix:prefix + 1])]
        cache = output.past_key_values
        for start in range(prefix, ids.shape[1] - 1, chunk):
            stop = min(start + chunk, ids.shape[1] - 1)
            output = self.model(
                input_ids=ids[:, start:stop],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=0,
            )
            losses.append(_token_nll(output.logits, ids[:, start + 1:stop + 1]))
            cache = output.past_key_values
        result = torch.cat(losses)
        if result.numel() != ids.shape[1] - prefix or cache.get_seq_length() != ids.shape[1] - 1:
            raise RuntimeError("The scored targets or the cache length do not match the document.")
        return result

    @torch.inference_mode()
    def score(self, token_ids: Sequence[int]) -> tuple[float, int]:
        if len(token_ids) <= self.prefix_tokens:
            raise ValueError("A scoring window needs at least one token after the prefix.")
        if None in self._w_bits:
            raise RuntimeError("The active weights are incomplete. Apply the policy again.")
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device).reshape(1, -1)
        cache = QuantizedDynamicCache(self.model.config, self._kv_bits)
        losses = self._score_cached(ids, self.prefix_tokens, self.chunk_tokens, cache)
        nll_sum = losses.double().sum().item()
        if not torch.isfinite(losses).all().item():
            raise RuntimeError("Nonfinite token NLL. Check the precision and the active policy.")
        return nll_sum, losses.numel()

    def _check_cache_update(self):
        kv_bits = (4,) + (16,) * (self.n_layers - 1)
        cache = QuantizedDynamicCache(self.model.config, kv_bits)
        key = torch.full((1, 1, 1, self.kv_group_size), 0.375, device=self.device, dtype=torch.float16)
        key[..., 0] = 1
        value = -key
        first_key, first_value = cache.update(key, value, 0)
        expected_step = torch.tensor(1 / 7, device=self.device, dtype=torch.float16).float()
        expected = (3 * expected_step).half().item()
        if first_key[..., 1].item() != expected or first_value[..., 1].item() != -expected:
            raise RuntimeError("The quantized cache did not store the expected K/V values.")
        second_key, second_value = cache.update(key * 2, value * 2, 0)
        torch.testing.assert_close(second_key[..., :1, :], first_key, rtol=0, atol=0)
        torch.testing.assert_close(second_value[..., :1, :], first_value, rtol=0, atol=0)
        torch.testing.assert_close(second_key[..., 1:, :], first_key * 2, rtol=0, atol=0)
        torch.testing.assert_close(second_value[..., 1:, :], first_value * 2, rtol=0, atol=0)

    @staticmethod
    def _check_nll(left, right, label):
        mae = (left - right).abs().mean().item()
        if not (mae <= SMOKE_NLL_ATOL):
            raise RuntimeError(f"{label}: token NLL MAE {mae:.6g} exceeds {SMOKE_NLL_ATOL}.")
        return mae

    @torch.inference_mode()
    def smoke(self, token_ids: Sequence[int]) -> dict:
        if len(token_ids) < 4:
            raise ValueError("Smoke checks need at least four input tokens.")
        ids = torch.as_tensor(token_ids[:24], dtype=torch.long, device=self.device).reshape(1, -1)
        prefix = min(8, ids.shape[1] // 2)
        chunk = min(self.chunk_tokens, 7)
        full = (16,) * self.n_layers
        saved_w, saved_kv = tuple(self._w_bits), self._kv_bits
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = monotonic()
        checks = {}

        self._check_cache_update()
        try:
            self.apply_policy(full, full)
            full_logits = self.model(input_ids=ids[:, :-1], use_cache=False).logits
            oracle = _token_nll(full_logits[:, prefix - 1:], ids[:, prefix:])
            default = self._score_cached(ids, prefix, chunk, None)
            custom = self._score_cached(
                ids, prefix, chunk, QuantizedDynamicCache(self.model.config, full)
            )
            torch.testing.assert_close(default, custom, rtol=0, atol=1e-6)
            checks["fp16_default_mae"] = (default - custom).abs().mean().item()
            checks["fp16_uncached_mae"] = self._check_nll(oracle, custom, "FP16 uncached oracle")
            serial = self._score_cached(
                ids, prefix, 1, QuantizedDynamicCache(self.model.config, full)
            )
            repeat = self._score_cached(
                ids, prefix, chunk, QuantizedDynamicCache(self.model.config, full)
            )
            checks["fp16_chunk_mae"] = self._check_nll(serial, custom, "FP16 serial versus chunk")
            checks["fp16_repeat_max_error"] = (repeat - custom).abs().max().item()
            torch.testing.assert_close(repeat, custom, rtol=0, atol=1e-6)
            del full_logits, oracle, default, custom

            low = (4,) * self.n_layers
            mixed_w = tuple(4 if index % 2 == 0 else 8 for index in range(self.n_layers))
            mixed_kv = tuple(8 if bit == 4 else 4 for bit in mixed_w)
            change_at = min(prefix + chunk - 1, ids.shape[1] - 2)
            changed_future = ids.clone()
            changed_future[:, change_at:] = (ids[:, change_at:] + 1) % self.model.config.vocab_size
            kv_only = self._score_cached(
                ids, prefix, chunk, QuantizedDynamicCache(self.model.config, low)
            )
            checks["kv_only_max_nll_difference"] = (kv_only - repeat).abs().max().item()
            if checks["kv_only_max_nll_difference"] <= 1e-6:
                raise RuntimeError("KV4 did not change token NLL for the smoke window.")
            for label, w_bits, kv_bits in (
                ("w4_kv4", low, low),
                ("mixed", mixed_w, mixed_kv),
            ):
                self.apply_policy(w_bits, kv_bits)
                serial = self._score_cached(
                    ids, prefix, 1, QuantizedDynamicCache(self.model.config, kv_bits)
                )
                batched = self._score_cached(
                    ids, prefix, chunk, QuantizedDynamicCache(self.model.config, kv_bits)
                )
                repeated = self._score_cached(
                    ids, prefix, chunk, QuantizedDynamicCache(self.model.config, kv_bits)
                )
                torch.testing.assert_close(repeated, batched, rtol=0, atol=1e-6)
                if change_at > prefix:
                    perturbed = self._score_cached(
                        changed_future, prefix, chunk, QuantizedDynamicCache(self.model.config, kv_bits)
                    )
                    preceding = slice(None, change_at - prefix)
                    torch.testing.assert_close(perturbed[preceding], batched[preceding], rtol=0, atol=1e-6)
                    checks[f"{label}_causal_suffix_checked"] = True
                mae = (serial - batched).abs().mean().item()
                if not torch.isfinite(serial).all().item() or not torch.isfinite(batched).all().item():
                    raise RuntimeError(f"{label}: nonfinite NLL in the cache check.")
                # Different input shapes can move low-bit scales/codes across rounding
                # thresholds. Only same-chunk replays are used for production comparisons.
                checks[f"{label}_serial_chunk_mae"] = mae
                checks[f"{label}_fixed_chunk_repeat_max_error"] = (repeated - batched).abs().max().item()
                if mae > SMOKE_NLL_ATOL:
                    print(f"{label}: serial/chunk diagnostic MAE={mae:.6f}; use the locked chunk for comparisons.",
                          flush=True)
            self.apply_policy(full, full)
            restored = self._score_cached(
                ids, prefix, chunk, QuantizedDynamicCache(self.model.config, full)
            )
            torch.testing.assert_close(restored, repeat, rtol=0, atol=1e-6)
            checks["fp16_after_weight_restore_max_error"] = (restored - repeat).abs().max().item()
        finally:
            self.apply_policy(saved_w, saved_kv)
        checks["cache_qdq_and_append"] = True
        checks["smoke_tokens"] = ids.shape[1]
        checks["smoke_prefix_tokens"] = prefix
        checks["smoke_chunk_tokens"] = chunk
        checks["formal_chunk_tokens"] = self.chunk_tokens
        checks["elapsed_seconds"] = monotonic() - started
        checks.update(self.runtime_stats())
        return checks


ModelScorer = QwenScorer
