"""Server-only scoring with an explicit output-head precision experiment.

The shared Colab scorer remains unchanged. Casting rounded FP16 logits to FP32
does not recover their precision; this head evaluates the projection in FP32
using a copy of the existing FP16 weights, without upcasting tied embeddings.
"""

import torch
import torch.nn.functional as F

from .qwen_eval import QwenScorer, _token_nll


class FP32OutputHead(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.register_buffer("projection_weight", original.weight.detach().to(dtype=torch.float32, copy=True), persistent=False)
        self.register_buffer("projection_bias", None if original.bias is None
                             else original.bias.detach().to(dtype=torch.float32, copy=True), persistent=False)
        self.enabled = True

    @property
    def weight(self):
        # Keep the original Parameter and its tie to the FP16 embedding intact.
        return self.original.weight

    def forward(self, hidden):
        if not self.enabled:
            return self.original(hidden)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return F.linear(hidden.float(), self.projection_weight, self.projection_bias)


def difference_report(left, right):
    if left.shape != right.shape or left.numel() == 0:
        raise RuntimeError("Smoke NLL vectors must have identical, nonempty shapes.")
    delta = (right.double() - left.double()).detach().cpu()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite NLL in the smoke comparison.")
    return {
        "token_count": delta.numel(), "mae": delta.abs().mean().item(),
        "max_abs_error": delta.abs().max().item(), "mean_signed_error": delta.mean().item(),
        "left_nll": left.detach().double().cpu().tolist(),
        "right_nll": right.detach().double().cpu().tolist(),
        "right_minus_left": delta.tolist(),
    }


class ServerQwenScorer(QwenScorer):
    def __init__(self, *args, logits_precision="fp32", **kwargs):
        if logits_precision not in ("fp16", "fp32"):
            raise ValueError("Logits precision must be fp16 or fp32.")
        super().__init__(*args, **kwargs)
        self.logits_precision = logits_precision
        self.smoke_diagnostics = {}
        if logits_precision == "fp32":
            self.model.lm_head = FP32OutputHead(self.model.lm_head).eval()

    def environment(self):
        details = super().environment()
        details["logits_projection_dtype"] = self.logits_precision
        details["scoring_variant"] = "server_output_precision_v1"
        if isinstance(self.model.lm_head, FP32OutputHead):
            weight = self.model.lm_head.projection_weight
            details["output_head_extra_mib"] = weight.numel() * weight.element_size() / 2**20
        return details

    def _check_nll(self, left, right, label):
        report = difference_report(left, right)
        self.smoke_diagnostics[label] = report
        print(f"  {label}: MAE={report['mae']:.8g}, max={report['max_abs_error']:.8g}", flush=True)
        # The original 0.005 gate remains authoritative, including in FP32-head mode.
        return super()._check_nll(left, right, label)

    @torch.inference_mode()
    def smoke(self, token_ids):
        self.smoke_diagnostics = {"logits_projection_dtype": self.logits_precision}
        if len(token_ids) < 4:
            raise ValueError("Smoke checks need at least four input tokens.")
        # A separate native-cache control measures how much uncached/cached
        # disagreement already exists without our custom KV implementation.
        ids = torch.as_tensor(token_ids[:24], dtype=torch.long, device=self.device).reshape(1, -1)
        prefix, chunk = min(8, ids.shape[1] // 2), min(self.chunk_tokens, 7)
        full = (16,) * self.n_layers
        saved_w, saved_kv = tuple(self._w_bits), self._kv_bits
        head = self.model.lm_head
        saved_enabled = head.enabled if isinstance(head, FP32OutputHead) else None
        try:
            self.apply_policy(full, full)
            if isinstance(head, FP32OutputHead):
                head.enabled = False
            logits = self.model(input_ids=ids[:, :-1], use_cache=False).logits
            oracle = _token_nll(logits[:, prefix - 1:], ids[:, prefix:])
            native = self._score_cached(ids, prefix, chunk, None)
            report = difference_report(oracle, native)
            self.smoke_diagnostics["native_fp16_uncached_vs_cached"] = report
            print(f"  Native FP16 control (diagnostic): MAE={report['mae']:.8g}", flush=True)
        finally:
            if isinstance(head, FP32OutputHead):
                head.enabled = saved_enabled
            self.apply_policy(saved_w, saved_kv)
        checks = super().smoke(token_ids)
        checks["diagnostics"] = self.smoke_diagnostics
        checks["logits_projection_dtype"] = self.logits_precision
        return checks
