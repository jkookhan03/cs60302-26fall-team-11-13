"""Compare the official full E2B wrapper against the locked text-only preflight.

Run only after the experiment GPU queue has finished. This diagnostic uses the
unchanged first training window, native DynamicCache, and the original scoring
shapes. After that check, it measures exploratory BOS sensitivity on the eight
fixed training windows only. It does not change model precision or apply QDQ.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import hf_hub_download
from transformers import DynamicCache, Gemma4ForConditionalGeneration

from src.records import digest, load_json, save_json


MODEL_ID = "google/gemma-4-E2B"
REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
WEIGHT_SHA256 = "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57"
TOLERANCE = 1e-7
ATTENTION_IMPLEMENTATIONS = {
    "": "sdpa", "text_config": "sdpa", "vision_config": "eager", "audio_config": "eager",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def score_native(model, ids, prefix=256, chunk=128):
    """Independent implementation of the frozen target indexing and shapes."""
    cache = DynamicCache(config=model.config.get_text_config())
    output = model(input_ids=ids[:, :prefix], cache=cache, use_cache=True, logits_to_keep=1)
    losses = [F.cross_entropy(output.logits[0].float(), ids[0, prefix:prefix + 1], reduction="none")]
    for start in range(prefix, ids.shape[1] - 1, chunk):
        stop = min(start + chunk, ids.shape[1] - 1)
        output = model(input_ids=ids[:, start:stop], cache=cache, use_cache=True, logits_to_keep=0)
        losses.append(F.cross_entropy(output.logits[0].float(), ids[0, start + 1:stop + 1], reduction="none"))
    values = torch.cat(losses)
    require(values.numel() == ids.shape[1] - prefix, "Scored target count differs from the protocol")
    require(cache.get_seq_length() == ids.shape[1] - 1, "Native cache length differs from the protocol")
    require(torch.isfinite(values).all().item(), "Nonfinite native token losses")
    return values


def bos_sensitivity(model, windows, window_zero_losses):
    """Keep every target fixed while adding the configured BOS to each context."""
    require(len(windows) == 8, "BOS diagnostic requires the eight fixed training windows")
    bos_id = model.config.get_text_config().bos_token_id
    require(type(bos_id) is int and bos_id >= 0, "Native text config has no valid BOS token ID")
    require(window_zero_losses.numel() == 768, "Window-zero baseline has the wrong target count")
    device = next(model.parameters()).device
    started = monotonic()
    rows = []
    for index, window in enumerate(windows):
        tokens = window["tokens"]
        require(window["document_id"].startswith("train:"), "BOS diagnostic received a non-training document")
        require(len(tokens) == 1024, "BOS diagnostic window must contain exactly 1024 tokens")
        bos_tokens = [bos_id] + tokens
        targets = tokens[256:]
        require(len(targets) == 768 and targets == bos_tokens[257:], "BOS changes scored target tokens")
        without_bos = window_zero_losses if index == 0 else score_native(
            model, torch.tensor([tokens], dtype=torch.long, device=device), prefix=256, chunk=128)
        with_bos = score_native(
            model, torch.tensor([bos_tokens], dtype=torch.long, device=device), prefix=257, chunk=128)
        require(without_bos.numel() == with_bos.numel() == 768, "BOS diagnostic scored unequal target counts")
        no_bos_nll = without_bos.double().sum().item() / 768
        bos_nll = with_bos.double().sum().item() / 768
        rows.append({
            "window_index": index, "window_id": window["id"], "document_id": window["document_id"],
            "n_tokens": 768, "identical_targets_verified": True, "target_tokens_sha256": digest(targets),
            "no_bos_nll": no_bos_nll, "bos_nll": bos_nll, "bos_minus_no_bos_nll": bos_nll - no_bos_nll,
        })
        print(json.dumps({"exploratory_train_bos_window": index,
                          "no_bos_nll": no_bos_nll, "bos_nll": bos_nll}), flush=True)
    no_bos_mean = sum(row["no_bos_nll"] for row in rows) / len(rows)
    bos_mean = sum(row["bos_nll"] for row in rows) / len(rows)
    return {
        "scope": "exploratory_training_only_bf16_input_format_sensitivity",
        "split": "train", "n_documents": 8, "n_tokens_per_document": 768,
        "dtype": "torch.bfloat16", "bos_token_id": bos_id, "bos_token_id_source": "native_text_config",
        "no_bos_sequence_tokens": 1024, "bos_sequence_tokens": 1025,
        "no_bos_prefix_tokens": 256, "bos_prefix_tokens": 257, "chunk_tokens": 128,
        "window_zero_baseline_reused": True, "quantized_policies_evaluated": False,
        "selection_modified": False, "documents": rows,
        "mean_no_bos_nll": no_bos_mean, "mean_bos_nll": bos_mean,
        "mean_bos_minus_no_bos_nll": bos_mean - no_bos_mean,
        "elapsed_seconds": monotonic() - started,
    }


def runtime_stats(device):
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "current_reserved_mib": torch.cuda.memory_reserved(device) / 2**20,
        "free_mib": free / 2**20,
        "total_mib": total / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "results/gemma/e2b")
    parser.add_argument("--cache-dir", type=Path, default=Path("D:/codex-gemma-cache/hub"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    started = monotonic()
    report = {"started_utc": utc(), "status": "running", "diagnostic": "official_full_wrapper_reference"}

    def save():
        report["elapsed_seconds"] = monotonic() - started
        save_json(args.output, report)

    try:
        protocol = load_json(args.reference_dir / "protocol.json")
        manifest = load_json(args.reference_dir / "manifest.json")
        preflight = load_json(args.reference_dir / "preflight.json")
        protocol_id = digest(protocol)
        require(protocol["model"] == {"model_id": MODEL_ID, "model_revision": REVISION}, "Unexpected model revision")
        require((protocol["sequence_tokens"], protocol["prefix_tokens"], protocol["chunk_tokens"]) == (1024, 256, 128),
                "Reference scoring geometry changed")
        require(protocol["dtype"] == "bfloat16", "Reference dtype changed")
        require(digest(manifest) == protocol["manifest_id"], "Reference manifest hash mismatch")
        require(preflight["protocol_id"] == protocol_id and preflight["status"] == "passed", "Invalid reference preflight")
        references = [row for row in preflight["measurements"] if row["condition"] == "bf16"]
        require(len(references) == 1 and references[0]["n_tokens"] == 768, "Expected one 768-target BF16 reference")
        reference_nll = references[0]["nll"]
        window = manifest["splits"]["train"][0]
        require(len(window["tokens"]) == 1024, "Reference training window is not 1024 tokens")
        expected_environment = protocol["environment"]
        require(expected_environment["attention_backend"] == "sdpa" and expected_environment["hub_kernels"] is False,
                "Reference attention implementation changed")
        require(expected_environment["rope_buffer_dtypes"] and
                set(expected_environment["rope_buffer_dtypes"].values()) == {"torch.float32"},
                "Reference protocol does not preserve FP32 RoPE")
        require(expected_environment["torch"] == torch.__version__ and
                expected_environment["transformers"] == transformers.__version__, "Reference package versions differ")
        report["reference"] = {
            "directory": str(args.reference_dir.resolve()), "protocol_id": protocol_id,
            "protocol_file_sha256": sha256((args.reference_dir / "protocol.json").read_bytes()).hexdigest(),
            "preflight_file_sha256": sha256((args.reference_dir / "preflight.json").read_bytes()).hexdigest(),
            "manifest_id": protocol["manifest_id"], "window_id": window["id"],
            "split": "train", "window_index": 0, "sequence_tokens": 1024,
            "prefix_tokens": 256, "chunk_tokens": 128, "n_tokens": 768, "bf16_nll": reference_nll,
        }
        report["script_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        weight_path = Path(hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION,
                                          cache_dir=str(args.cache_dir), local_files_only=True))
        report["checkpoint"] = {
            "model_id": MODEL_ID, "revision": REVISION, "weights_path": str(weight_path),
            "weights_bytes": weight_path.stat().st_size, "expected_weights_sha256": WEIGHT_SHA256,
            "weights_rehashed_in_this_diagnostic": False, "local_files_only": True,
        }
        require(torch.cuda.is_available(), "CUDA is required for the locked reference comparison")
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = expected_environment["allow_tf32"]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = expected_environment[
            "allow_bf16_reduced_precision_reduction"]
        report["environment"] = {
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
            "device_capability": list(torch.cuda.get_device_capability(device)),
            "dtype": "torch.bfloat16", "attention_backend": "sdpa", "hub_kernels": False,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "model_class": "Gemma4ForConditionalGeneration", "text_only_inputs": True,
            "component_attention_backends": ATTENTION_IMPLEMENTATIONS,
        }
        require(report["environment"]["gpu"] == expected_environment["gpu"], "Reference GPU differs")
        save()
        print("Loading official full Gemma4ForConditionalGeneration from the pinned local checkpoint", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        load_started = monotonic()
        model, loading_info = Gemma4ForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=REVISION, cache_dir=str(args.cache_dir), local_files_only=True,
            dtype=torch.bfloat16, device_map="cuda", attn_implementation=ATTENTION_IMPLEMENTATIONS,
            use_safetensors=True,
            use_kernels=False, output_loading_info=True,
        )
        model.eval().requires_grad_(False)
        report["load_seconds"] = monotonic() - load_started
        report["checkpoint"]["loading_info"] = {
            key: sorted(value) if isinstance(value, set) else value for key, value in loading_info.items()
        }
        require(not loading_info.get("missing_keys") and not loading_info.get("mismatched_keys"),
                "Official wrapper checkpoint load is incomplete")
        rope_dtypes = {name: str(buffer.dtype) for name, buffer in model.model.language_model.rotary_emb.named_buffers()
                       if "inv_freq" in name}
        report["environment"]["rope_buffer_dtypes"] = rope_dtypes
        require(rope_dtypes and set(rope_dtypes.values()) == {"torch.float32"}, "Native RoPE buffers are not FP32")
        ids = torch.tensor([window["tokens"]], dtype=torch.long, device=device)
        score_started = monotonic()
        values = score_native(model, ids)
        native_sum = values.double().sum().item()
        native_nll = native_sum / values.numel()
        difference = native_nll - reference_nll
        report["comparison"] = {
            "native_nll_sum": native_sum, "native_nll": native_nll, "reference_nll": reference_nll,
            "n_tokens": values.numel(), "native_minus_reference_nll": difference,
            "absolute_difference": abs(difference), "absolute_tolerance": TOLERANCE,
            "passed": abs(difference) <= TOLERANCE, "score_seconds": monotonic() - score_started,
            "native_token_losses": values.cpu().tolist(),
        }
        report["runtime"] = runtime_stats(device)
        require(abs(difference) <= TOLERANCE, f"Official wrapper differs from text-only reference by {difference:.12g}")
        save()
        print(json.dumps({key: value for key, value in report["comparison"].items() if key != "native_token_losses"}), flush=True)
        report["bos_sensitivity"] = bos_sensitivity(model, manifest["splits"]["train"], values)
        report["runtime_after_bos_sensitivity"] = runtime_stats(device)
        report["status"] = "passed"
        report["completed_utc"] = utc()
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
