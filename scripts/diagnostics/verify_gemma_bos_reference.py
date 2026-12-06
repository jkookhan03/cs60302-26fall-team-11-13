"""Verify a BOS experiment's first training score with the official full wrapper.

Run only when the experiment GPU queue is idle. The reference directory supplies
the pinned E2B/E4B model, manifest, environment, and BF16 preflight score. No
validation/test scores are read and no allocation is selected or changed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, Gemma4ForConditionalGeneration

from scripts.diagnostics.verify_gemma_native_wrapper import (
    ATTENTION_IMPLEMENTATIONS, require, runtime_stats, score_native, utc,
)
from src.records import digest, load_json, save_json


TOLERANCE = 1e-7
MODEL_REVISIONS = {
    "google/gemma-4-E2B": "433813a669639fd7eaa83155828e9000ed357d53",
    "google/gemma-4-E4B": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
}


def reference_inputs(reference_dir, config):
    """Check the frozen reference before any GPU allocation."""
    protocol = load_json(reference_dir / "protocol.json")
    manifest = load_json(reference_dir / "manifest.json")
    preflight = load_json(reference_dir / "preflight.json")
    protocol_id = digest(protocol)
    require(protocol.get("version") == 2 and protocol.get("input_format") == "bos", "Expected a v2 BOS protocol")
    require((protocol["sequence_tokens"], protocol["prefix_tokens"], protocol["chunk_tokens"]) == (1025, 257, 128),
            "Reference must use BOS sequence1025/prefix257/chunk128")
    require((protocol["raw_sequence_tokens"], protocol["raw_prefix_tokens"], protocol["scored_tokens"]) == (1024, 256, 768),
            "Reference raw-window or target lengths changed")
    require(protocol["geometry"]["budget_sequence_tokens"] == 1025, "Reference KV budget uses the wrong input length")
    require(protocol["dtype"] == "bfloat16", "Reference must use BF16")
    require(digest(manifest) == protocol["manifest_id"], "Reference manifest hash mismatch")
    require(preflight["protocol_id"] == protocol_id and preflight["status"] == "passed", "Invalid reference preflight")
    rows = [row for row in preflight["measurements"] if row["condition"] == "bf16"]
    require(len(rows) == 1 and rows[0]["n_tokens"] == 768, "Expected one 768-target BF16 reference")
    window = manifest["splits"]["train"][0]
    require(window["document_id"].startswith("train:"), "Reference window is not a training document")
    text_config = config.get_text_config()
    bos_id = text_config.bos_token_id
    require(type(bos_id) is int and bos_id >= 0, "Native text config has no valid BOS ID")
    require(protocol["bos_token_id"] == bos_id and protocol["vocab_size"] == text_config.vocab_size,
            "Reference formatting differs from the native text config")
    raw_tokens = window["tokens"]
    require(manifest["sequence_tokens"] == 1024 and len(raw_tokens) == 1024, "Reference raw window must contain1024 tokens")
    require(all(type(token) is int and 0 <= token < text_config.vocab_size for token in raw_tokens), "Invalid raw token ID")
    tokens = [bos_id, *raw_tokens]
    require(len(tokens[257:]) == 768 and tokens[257:] == raw_tokens[256:], "BOS changes the scored target tokens")
    return protocol, manifest, preflight, window, tokens, rows[0]["nll"], bos_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("D:/codex-gemma-cache/hub"))
    args = parser.parse_args()
    started = monotonic()
    report = {"started_utc": utc(), "status": "running", "diagnostic": "official_full_wrapper_bos_reference"}

    def save():
        report["elapsed_seconds"] = monotonic() - started
        save_json(args.output, report)

    try:
        spec = load_json(args.reference_dir / "protocol.json")["model"]
        require(MODEL_REVISIONS.get(spec["model_id"]) == spec["model_revision"],
                "Expected an exact registered E2B/E4B model and revision pair")
        config_path = Path(hf_hub_download(spec["model_id"], "config.json", revision=spec["model_revision"],
                                          cache_dir=str(args.cache_dir), local_files_only=True))
        config = AutoConfig.from_pretrained(spec["model_id"], revision=spec["model_revision"],
                                           cache_dir=str(args.cache_dir), local_files_only=True)
        require(config.model_type == "gemma4", "Native config is not Gemma4")
        protocol, manifest, preflight, window, tokens, reference_nll, bos_id = reference_inputs(args.reference_dir, config)
        expected = protocol["environment"]
        require(expected["prefix_tokens"] == 257 and expected["chunk_tokens"] == 128,
                "Reference scorer environment has different input shapes")
        require(expected["attention_backend"] == "sdpa" and expected["hub_kernels"] is False,
                "Reference attention implementation changed")
        require(expected["rope_buffer_dtypes"] and set(expected["rope_buffer_dtypes"].values()) == {"torch.float32"},
                "Reference protocol does not preserve FP32 RoPE")
        require(expected["torch"] == torch.__version__ and expected["transformers"] == transformers.__version__,
                "Reference package versions differ")
        report["source_hashes"] = {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), Path(__file__).resolve().with_name("verify_gemma_native_wrapper.py"),
                         ROOT / "src/records.py")
        }
        report["checkpoint"] = {
            "model_id": spec["model_id"], "requested_model_revision": spec["model_revision"],
            "revision_validation": "exact_registered_model_revision_pair",
            "config_path": str(config_path), "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
            "local_files_only": True,
        }
        report["reference"] = {
            "directory": str(args.reference_dir.resolve()), "protocol_id": digest(protocol),
            "protocol_file_sha256": sha256((args.reference_dir / "protocol.json").read_bytes()).hexdigest(),
            "preflight_file_sha256": sha256((args.reference_dir / "preflight.json").read_bytes()).hexdigest(),
            "manifest_id": protocol["manifest_id"], "window_id": window["id"], "document_id": window["document_id"],
            "input_windows_id": protocol["input_windows_id"], "raw_sequence_tokens": 1024,
            "split": "train", "window_index": 0, "sequence_tokens": 1025, "prefix_tokens": 257,
            "chunk_tokens": 128, "n_tokens": 768, "bos_token_id": bos_id, "bos_token_id_source": "native_text_config",
            "input_tokens_sha256": digest(tokens), "target_tokens_sha256": digest(tokens[257:]),
            "identical_raw_targets_verified": True, "appended_eos": False,
            "bf16_nll": reference_nll,
        }
        require(torch.cuda.is_available(), "CUDA is required for the locked reference comparison")
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = expected["allow_tf32"]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = expected["allow_bf16_reduced_precision_reduction"]
        report["environment"] = {
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
            "device_capability": list(torch.cuda.get_device_capability(device)), "dtype": "torch.bfloat16",
            "attention_backend": "sdpa", "component_attention_backends": ATTENTION_IMPLEMENTATIONS,
            "hub_kernels": False, "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "model_class": "Gemma4ForConditionalGeneration", "text_only_inputs": True,
        }
        require(report["environment"]["gpu"] == expected["gpu"], "Reference GPU differs")
        save()
        print(f"Loading pinned official full wrapper: {spec['model_id']}", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        load_started = monotonic()
        model, loading_info = Gemma4ForConditionalGeneration.from_pretrained(
            spec["model_id"], revision=spec["model_revision"], cache_dir=str(args.cache_dir), local_files_only=True,
            config=config, dtype=torch.bfloat16, device_map="cuda", attn_implementation=ATTENTION_IMPLEMENTATIONS,
            use_safetensors=True, use_kernels=False, output_loading_info=True,
        )
        model.eval().requires_grad_(False)
        report["load_seconds"] = monotonic() - load_started
        report["checkpoint"]["loading_info"] = {
            key: sorted(value) if isinstance(value, set) else value for key, value in loading_info.items()
        }
        require(not loading_info.get("missing_keys") and not loading_info.get("mismatched_keys"), "Incomplete wrapper load")
        require(model.config.get_text_config().bos_token_id == bos_id, "Loaded model BOS ID differs")
        require(model.model.language_model.embed_tokens.weight.dtype == torch.bfloat16, "Native text weights are not BF16")
        rope_dtypes = {name: str(buffer.dtype) for name, buffer in model.model.language_model.rotary_emb.named_buffers()
                       if "inv_freq" in name}
        report["environment"]["rope_buffer_dtypes"] = rope_dtypes
        require(rope_dtypes and set(rope_dtypes.values()) == {"torch.float32"}, "Native RoPE buffers are not FP32")
        score_started = monotonic()
        values = score_native(model, torch.tensor([tokens], dtype=torch.long, device=device), prefix=257, chunk=128)
        require(values.numel() == 768, "Native wrapper scored the wrong number of targets")
        native_sum = values.double().sum().item()
        native_nll = native_sum / 768
        difference = native_nll - reference_nll
        report["comparison"] = {
            "native_nll_sum": native_sum, "native_nll": native_nll, "reference_nll": reference_nll, "n_tokens": 768,
            "native_minus_reference_nll": difference, "absolute_difference": abs(difference),
            "absolute_tolerance": TOLERANCE, "passed": abs(difference) <= TOLERANCE,
            "score_seconds": monotonic() - score_started, "native_token_losses": values.cpu().tolist(),
        }
        report["runtime"] = runtime_stats(device)
        require(abs(difference) <= TOLERANCE, f"Official BOS wrapper differs from reference by {difference:.12g}")
        report["status"] = "passed"
        report["completed_utc"] = utc()
        print(json.dumps({key: value for key, value in report["comparison"].items() if key != "native_token_losses"}), flush=True)
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
