"""Measure W/KV swaps separately around the archived independent allocation."""

import argparse
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation import Policy, paired_ci
from src.records import (MODEL_REVISION, PREFIX, SCORED, SEQUENCE, SOURCE_FILES,
                         digest, freeze_json, save_csv, save_json)
from src.windows import DATASET_REVISION, _split_rows, iter_documents

AUDIT = ROOT / "docs/assets/final-results/audit"
FIELDS = ("run_id", "condition", "policy", "window_id", "nll_sum", "n_tokens", "seconds")
CONTRASTS = {
    "w_swap_effect": {"w_swap": 1, "independent": -1},
    "kv_swap_effect": {"kv_swap": 1, "independent": -1},
    "joint_effect": {"joint": 1, "independent": -1},
    "swap_interaction": {"joint": 1, "w_swap": -1, "kv_swap": -1, "independent": 1},
}


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def policies_for(lock, rank):
    base = Policy.from_json(lock["policies"]["independent"])
    chosen = Policy.from_json(lock["candidates"]["interaction"][rank - 1])
    return {
        "independent": base, "w_swap": Policy(chosen.w, base.kv),
        "kv_swap": Policy(base.w, chosen.kv), "joint": chosen,
    }


def reconstruct_windows(model_dir, split, count):
    from transformers import AutoTokenizer

    with (AUDIT / "window-index.csv").open(newline="") as handle:
        ids = [r["window_id"] for r in csv.DictReader(handle) if r["split"] == split][:count]
    if len(ids) != count:
        raise ValueError("Not enough archived windows for the requested split.")
    wanted = {wid.rsplit(":", 1)[0] for wid in ids}
    articles = {key: text for key, text in iter_documents(_split_rows(split), split) if key in wanted}
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    windows = []
    for wid in ids:
        article, offset = wid.rsplit(":", 1)
        tokens = tokenizer.encode(articles[article], add_special_tokens=False)
        tokens = tokens[int(offset):int(offset) + SEQUENCE]
        if len(tokens) != SEQUENCE:
            raise ValueError(f"Window {wid} does not contain {SEQUENCE} tokens.")
        windows.append({"id": wid, "tokens": tokens})
    return windows


def load_checkpoint(path, run_id, policies, ids):
    rows = {}
    if not path.exists():
        return rows
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected checkpoint columns.")
        for row in reader:
            key = (row["condition"], row["window_id"])
            if (row["run_id"] != run_id or key in rows or key[0] not in policies
                    or key[1] not in ids or row["policy"] != policies[key[0]].key
                    or int(row["n_tokens"]) != SCORED
                    or not math.isfinite(float(row["nll_sum"])) or float(row["nll_sum"]) < 0):
                raise ValueError("Checkpoint is incompatible, duplicated, or invalid.")
            rows[key] = row
    return rows


def summarize(rows, ids, full_split):
    values = {
        label: [float(rows[(label, wid)]["nll_sum"]) / SCORED for wid in ids]
        for label in ("independent", "w_swap", "kv_swap", "joint")
    }
    result = {"mean_nll": {k: math.fsum(v) / len(v) for k, v in values.items()}, "contrasts": {}}
    for name, coefficients in CONTRASTS.items():
        delta = [math.fsum(weight * values[label][i] for label, weight in coefficients.items())
                 for i in range(len(ids))]
        entry = {"estimate": math.fsum(delta) / len(delta), "document_differences": delta}
        if full_split:
            entry["ci95"] = list(paired_ci(delta, seed=42, resamples=5000))
        result["contrasts"][name] = entry
    return result


def archived_replay(rows, policies, ids):
    with (AUDIT / "validation-document-scores.csv").open(newline="") as handle:
        archived = {(r["policy"], r["window_id"]): float(r["nll_sum"]) / int(r["n_tokens"])
                    for r in csv.DictReader(handle)}
    drift = {}
    for label in ("independent", "joint"):
        deltas = [float(rows[(label, wid)]["nll_sum"]) / SCORED - archived[(policies[label].key, wid)]
                  for wid in ids]
        drift[label] = {"mean_nll_shift": math.fsum(deltas) / len(deltas),
                        "max_document_abs_nll_shift": max(map(abs, deltas))}
    return drift


def attention_context(backend):
    if backend == "auto":
        return nullcontext()
    if backend != "math":
        raise ValueError(f"Unsupported SDPA backend: {backend}")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.MATH)


@contextmanager
def precision_context(mode):
    """Keep FP16 tensors, but avoid reduced-precision GEMM reductions in stable mode."""
    if mode == "legacy":
        yield
        return
    if mode != "stable":
        raise ValueError(f"Unsupported numerical mode: {mode}")
    import torch

    # These are process-wide flags. Restore them even if loading or smoke fails.
    matmul = torch.backends.cuda.matmul
    saved = (matmul.allow_tf32, matmul.allow_fp16_reduced_precision_reduction,
             torch.backends.cudnn.allow_tf32)
    try:
        matmul.allow_tf32 = False
        matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        (matmul.allow_tf32, matmul.allow_fp16_reduced_precision_reduction,
         torch.backends.cudnn.allow_tf32) = saved


def numerical_settings():
    import torch
    cuda = torch.backends.cuda
    return {
        "sdpa_math_enabled": cuda.math_sdp_enabled(),
        "sdpa_flash_enabled": cuda.flash_sdp_enabled(),
        "sdpa_mem_efficient_enabled": cuda.mem_efficient_sdp_enabled(),
        "sdpa_cudnn_enabled": cuda.cudnn_sdp_enabled(),
        "matmul_allow_tf32": cuda.matmul.allow_tf32,
        "matmul_allow_fp16_reduced_precision_reduction": cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def checked_smoke(scorer, tokens, output, run_id, backend, numerics="stable"):
    # Preserve the shared acceptance threshold; a failed check never permits scoring.
    record = {"run_id": run_id, "sdpa_backend": backend, "numerics": numerics,
              "numerical_settings": numerical_settings()}
    try:
        record.update(scorer.smoke(tokens))
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        record["diagnostics"] = getattr(scorer, "smoke_diagnostics", {})
        save_json(output / "smoke.json", record)
        print(f"Smoke check failed; details saved to {output / 'smoke.json'}", flush=True)
        raise
    record["status"] = "passed"
    save_json(output / "smoke.json", record)
    for key in ("fp16_default_mae", "fp16_uncached_mae", "fp16_chunk_mae",
                "fp16_repeat_max_error"):
        if key in record:
            print(f"  {key}: {record[key]:.8g}", flush=True)
    print(f"Smoke check passed; details saved to {output / 'smoke.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/data/LLMs/Qwen2.5-1.5B"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--documents", type=int, default=2)
    parser.add_argument("--candidate-rank", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--chunk-tokens", type=int, default=128)
    parser.add_argument("--sdpa-backend", choices=("auto", "math"), default="math",
                        help="Default: math for smoke AND scoring; auto retains automatic kernel selection.")
    parser.add_argument("--numerics", choices=("stable", "legacy"), default="stable",
                        help="Default: stable disables TF32 and reduced-precision FP16 GEMM reductions; model remains FP16.")
    parser.add_argument("--logits-precision", choices=("fp16", "fp32"), default="fp32",
                        help="Default: FP32 output projection for smoke AND scoring; decoder and KV remain FP16.")
    parser.add_argument("--smoke-only", action="store_true",
                        help="Save the shared smoke report and exit before any document scoring.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    full_count = {"train": 8, "validation": 16}[args.split]
    if not 1 <= args.documents <= full_count or args.chunk_tokens < 1:
        parser.error("Use 1–8 train or 1–16 validation documents and a positive chunk size.")
    # Guard before importing torch; the launcher sets visibility before Python starts.
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not uuid.startswith("GPU-") or "\n" in uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        parser.error("Launch via: bash scripts/run_gpu0.sh python scripts/run_interaction_diagnostic.py ...")

    # Keep the same backend for smoke checks AND every scored condition.
    with precision_context(args.numerics), attention_context(args.sdpa_backend):
        run_experiment(args, uuid)


def run_experiment(args, uuid):
    import torch
    import transformers
    from src.server_scoring import ServerQwenScorer

    full_count = {"train": 8, "validation": 16}[args.split]
    if transformers.__version__ != "4.57.1":
        raise RuntimeError("Install the pinned stack: python -m pip install -r requirements-server.txt")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU (physical GPU 0) is required.")
    model_dir = args.model_dir.resolve()
    model_config = read_json(model_dir / "config.json")
    if (model_config.get("model_type") != "qwen2" or model_config.get("num_hidden_layers") != 28
            or model_config.get("hidden_size") != 1536):
        raise ValueError("Expected the local Qwen2.5-1.5B model with 28 decoder layers.")
    weights = sorted(model_dir.glob("*.safetensors"))
    if not weights:
        raise ValueError("No safetensors weights found in the local model directory.")
    print("Fingerprinting local weights and tokenizer...", flush=True)
    model_files = sorted({*weights, *model_dir.glob("*.json"), *model_dir.glob("*.txt")})
    fingerprints = {p.name: sha256(p) for p in model_files}
    lock = read_json(AUDIT / "run-ab/core-policy-lock.json")
    policies = policies_for(lock, args.candidate_rank)
    print(f"Preparing {args.documents} archived {args.split} windows; no test data is read.", flush=True)
    windows = reconstruct_windows(model_dir, args.split, args.documents)
    ids = [w["id"] for w in windows]
    output = args.output_dir or ROOT / "results/interaction_diagnostic" / (
        f"{args.split}_n{args.documents}_rank{args.candidate_rank}_chunk{args.chunk_tokens}"
        f"_sdpa_{args.sdpa_backend}_numerics_{args.numerics}_logits_{args.logits_precision}_v3"
    )
    output.mkdir(parents=True, exist_ok=True)
    print(f"SDPA backend: {args.sdpa_backend}; numerics: {args.numerics}; "
          "shared FP16 smoke tolerance remains 0.005.", flush=True)
    print(f"Decoder/KV: FP16; output projection: {args.logits_precision}.", flush=True)
    print(f"Loading {model_dir} on physical GPU 0...", flush=True)
    scorer = ServerQwenScorer(str(model_dir), MODEL_REVISION, PREFIX, args.chunk_tokens,
                             device="cuda:0", logits_precision=args.logits_precision)
    config = {
        "split": args.split, "documents": args.documents, "candidate_rank": args.candidate_rank,
        "policies": {k: p.to_json() for k, p in policies.items()}, "windows_digest": digest(windows),
        "model_path": str(model_dir), "model_files_sha256": fingerprints,
        "expected_model_revision": MODEL_REVISION,
        "model_revision_independently_verified": False,
        "original_token_manifest_verified": False, "dataset_revision": DATASET_REVISION,
        "environment": scorer.environment(), "gpu_uuid": uuid,
        "sdpa_backend": args.sdpa_backend, "numerics": args.numerics,
        "logits_precision": args.logits_precision,
        "numerical_settings": numerical_settings(),
        "cuda_driver": subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        "source_hashes": {name: sha256(ROOT / "src" / name)
                          for name in (*SOURCE_FILES, "server_scoring.py")},
        "runner_sha256": sha256(__file__), "policy_lock_sha256": sha256(AUDIT / "run-ab/core-policy-lock.json"),
    }
    from importlib.metadata import version
    config["packages"] = {name: version(name) for name in ("huggingface-hub", "tokenizers", "pyarrow")}
    freeze_json(output / "run-config.json", config)
    freeze_json(output / "windows.json", {"split": args.split, "windows": windows})
    run_id = digest(config)
    checkpoint = output / "document_scores.csv"
    rows = load_checkpoint(checkpoint, run_id, policies, ids)
    print("Running shared cache/weight/scoring smoke checks...", flush=True)
    checked_smoke(scorer, windows[0]["tokens"], output, run_id, args.sdpa_backend, args.numerics)
    if args.smoke_only:
        print("Smoke-only run complete; no experiment document scores were computed.", flush=True)
        return
    for label, policy in policies.items():
        todo = [w for w in windows if (label, w["id"]) not in rows]
        if not todo:
            print(f"{label}: already complete", flush=True)
            continue
        scorer.apply_policy(policy.w, policy.kv)
        for window in todo:
            torch.cuda.synchronize()
            started = monotonic()
            total, count = scorer.score(window["tokens"])
            torch.cuda.synchronize()
            if count != SCORED or not math.isfinite(total):
                raise ValueError("Invalid document score.")
            rows[(label, window["id"])] = dict(
                run_id=run_id, condition=label, policy=policy.key, window_id=window["id"],
                nll_sum=total, n_tokens=count, seconds=monotonic() - started,
            )
            save_csv(checkpoint, FIELDS, [rows[(name, wid)] for name in policies for wid in ids
                                         if (name, wid) in rows])
            print(f"{label}: {window['id']} NLL={total / count:.6f} ({len(rows)}/{4 * len(ids)})", flush=True)
    result = summarize(rows, ids, args.documents == full_count)
    result.update(run_id=run_id, split=args.split, window_ids=ids,
                  sdpa_backend=args.sdpa_backend,
                  numerics=args.numerics,
                  logits_precision=args.logits_precision,
                  is_full_archived_split=args.documents == full_count,
                  original_token_manifest_verified=False,
                  scope="Exploratory swap effects around independent; not the original FP16 interaction A.")
    if args.split == "validation":
        result["archived_replay_drift"] = archived_replay(rows, policies, ids)
    result["limitations"] = [
        "Windows are reconstructed; original token manifest and model revision were not independently verified.",
        "Train/validation results and new/archived runtime differences must be compared before attributing causes.",
        "A forced math SDPA backend differs from the archive's automatic kernel selection; inspect replay drift.",
        "Stable numerics disables TF32 and reduced-precision FP16 GEMM reductions; compare only matching settings.",
        "FP32 output projection is a distinct scoring variant from the archived FP16 head; all policies use the same chosen precision.",
        "The shared smoke check records, but does not reject, low-bit serial/chunk differences above 0.005.",
        "Swap interaction includes several changed layers and is not an isolated single-layer W/KV effect.",
    ]
    save_json(output / "results.json", result)
    summary = [{"condition": label, "nll": nll,
                "delta_vs_independent": nll - result["mean_nll"]["independent"]}
               for label, nll in result["mean_nll"].items()]
    save_csv(output / "summary.csv", ("condition", "nll", "delta_vs_independent"), summary)
    for row in summary:
        print(f"{row['condition']:<14} NLL={row['nll']:.6f} delta={row['delta_vs_independent']:+.6f}")
    print("Swap interaction:", result["contrasts"]["swap_interaction"]["estimate"])
    if "archived_replay_drift" in result:
        print("Drift from archived validation:", json.dumps(result["archived_replay_drift"]))
    print(f"Saved: {output}")
    if args.documents != full_count:
        print("This is a partial-split run for execution/replay checks, not a final experimental conclusion.")


if __name__ == "__main__":
    main()
