"""Isolate Gemma BF16 shape drift using the first training article only."""

from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache
from transformers.utils import logging

from src.gemma_eval import GemmaScorer
from src.gemma_experiment import MODEL_SPECS


logging.set_verbosity_error()
DESTINATION = Path(__file__).with_suffix(".json")
report = {"started_utc": datetime.now(timezone.utc).isoformat(), "checks": {}}
started = monotonic()


def save():
    report["elapsed_seconds"] = monotonic() - started
    DESTINATION.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def difference(left, right):
    values = left.double() - right.double()
    return {"mae": values.abs().mean().item(), "max_error": values.abs().max().item(),
            "signed_mean": values.mean().item()}


@torch.inference_mode()
def compare(scorer, ids, math_only):
    with sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext():
        cached = scorer._score_cached(ids, 8, 7, DynamicCache(config=scorer.config))
        full = scorer.model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=0).logits
        oracle = F.cross_entropy(full[0, 7:].float(), ids[0, 8:], reduction="none")
        full_cached = scorer.model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=0,
                                   cache=DynamicCache(config=scorer.config)).logits
        full_losses = F.cross_entropy(full_cached[0, 7:].float(), ids[0, 8:], reduction="none")
        one = scorer.model(input_ids=ids[:, :8], use_cache=True, logits_to_keep=1,
                           cache=DynamicCache(config=scorer.config)).logits[:, -1]
        all_prefix = scorer.model(input_ids=ids[:, :8], use_cache=True, logits_to_keep=0,
                                  cache=DynamicCache(config=scorer.config)).logits[:, -1]
        one_loss = F.cross_entropy(one.float(), ids[:, 8], reduction="none")
        prefix_loss = F.cross_entropy(all_prefix.float(), ids[:, 8], reduction="none")
        return {
            "dtype": str(next(scorer.model.parameters()).dtype), "math_only": math_only,
            "cached_nll": cached.double().mean().item(), "uncached_nll": oracle.double().mean().item(),
            "cached_minus_uncached": difference(cached, oracle),
            "full_cache_minus_uncached": difference(full_losses, oracle),
            "full_cache_logits_minus_uncached": difference(full_cached, full),
            "prefix_keep1_minus_keep0_nll": difference(one_loss, prefix_loss),
            "prefix_keep1_minus_keep0_logits": difference(one, all_prefix),
            "cached_token_losses": cached.tolist(), "uncached_token_losses": oracle.tolist(),
            "runtime": scorer.runtime_stats(),
        }


@torch.inference_mode()
def convert_float32(scorer):
    total = len(list(scorer.model.parameters()))
    for index, parameter in enumerate(scorer.model.parameters(), 1):
        if parameter.is_floating_point() and parameter.dtype != torch.float32:
            # Cast on CPU, free the old GPU storage, then upload. Reassigning data
            # preserves tied Parameter identity and bounds GPU conversion peaks.
            cpu_half = parameter.detach().to("cpu", copy=True)
            cpu_float = cpu_half.float()
            del cpu_half
            parameter.data = torch.empty(0, dtype=parameter.dtype, device=parameter.device)
            torch.cuda.empty_cache()
            parameter.data = cpu_float.to("cuda")
            del cpu_float
        if index % 50 == 0 or index == total:
            print(f"Converted {index}/{total} parameters", flush=True)
    for module in scorer.model.modules():
        for name, buffer in module._buffers.items():
            if buffer is not None and buffer.is_floating_point() and buffer.dtype != torch.float32:
                module._buffers[name] = buffer.float()
    torch.cuda.empty_cache()


try:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    scorer = GemmaScorer(**MODEL_SPECS["e2b"])
    report["environment"] = scorer.environment()
    tokens = json.loads(Path("results/gemma/e2b/manifest.json").read_text(encoding="utf-8"))["splits"]["train"][0]["tokens"]
    ids = torch.tensor([tokens[:32]], device="cuda")
    report["checks"]["bf16_math"] = compare(scorer, ids, True)
    print("BF16 math", json.dumps(report["checks"]["bf16_math"]), flush=True)
    save()
    with torch.inference_mode():
        long_ids = torch.tensor([tokens], device="cuda")
        native = scorer._score_cached(long_ids, 256, 128, DynamicCache(config=scorer.config))
        hooked = scorer._score_cached(long_ids, 256, 128, scorer._new_cache())
        report["checks"]["bf16_training_window"] = {
            "native_nll": native.double().mean().item(), "hooked_nll": hooked.double().mean().item(),
            "scored_tokens": native.numel(), "hooked_minus_native": difference(hooked, native),
            "runtime": scorer.runtime_stats(),
        }
        del native, hooked, long_ids
    print("BF16 full window", json.dumps(report["checks"]["bf16_training_window"]), flush=True)
    save()
    convert_float32(scorer)
    print("FP32 conversion complete", json.dumps(scorer.runtime_stats()), flush=True)
    report["checks"]["fp32_math"] = compare(scorer, ids, True)
    print("FP32 math", json.dumps(report["checks"]["fp32_math"]), flush=True)
    save()
    report["checks"]["fp32_default"] = compare(scorer, ids, False)
    print("FP32 default", json.dumps(report["checks"]["fp32_default"]), flush=True)
    report["status"] = "complete"
except BaseException as exc:
    report["status"] = "failed"
    report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    raise
finally:
    save()
