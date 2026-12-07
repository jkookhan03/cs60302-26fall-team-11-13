"""Reprofile Qwen2.5-7B, select its own policies, and run A/B on GPU 0."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_interaction_diagnostic import (
    attention_context, checked_smoke, numerical_settings, policies_for,
    precision_context, sha256, summarize,
)
from src.allocation import best_policy, rank_candidates
from src.layer_profile import merge_profiles, run_profile
from src.pipeline import (
    CORE_LOCK, SEARCH_PLAN, TEST_LOCK, _candidate_means, _cost, load_core, run_test,
)
from src.records import (
    PREFIX, SCORED, SEQUENCE, SOURCE_FILES, PauseRun, RunBudget, ScoreCache,
    Workspace, digest, freeze_json, load_json, save_csv, save_json,
)
from src.windows import DATASET_REVISION, _split_rows, select_windows


def validate_model(config):
    expected = {"model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584,
                "num_attention_heads": 28, "num_key_value_heads": 4,
                "intermediate_size": 18944}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected Qwen2.5-7B (28 layers, hidden 3584, 28 query / 4 KV heads).")
    if config.get("use_sliding_window", False):
        raise ValueError("The shared scorer requires full attention.")


def validate_windows(windows, split, count, vocab_size):
    if len(windows) != count:
        raise ValueError("Unexpected document count in the saved windows.")
    seen = set()
    for item in windows:
        doc, start, tokens = item["document_id"], item["start"], item["tokens"]
        if (not doc.startswith(split + ":") or doc in seen or type(start) is not int or start < 0
                or item["id"] != f"{doc}:{start:06d}" or len(tokens) != SEQUENCE
                or any(type(t) is not int or not 0 <= t < vocab_size for t in tokens)):
            raise ValueError("Invalid, duplicated or incompatible token window.")
        seen.add(doc)


class ServerWorkspace(Workspace):
    """Reuse the shared scoring/checkpoint interfaces, with local model identity.

    Windows are materialized by split. The test split cannot be opened until
    run_test has frozen the selected A/B inputs in TEST_LOCK.
    """

    def __init__(self, args, runtime):
        self.root = args.output_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.args = args
        self.model_dir = args.model_dir.resolve()
        self.chunk_tokens = args.chunk_tokens
        self.counts = {"train": args.train_documents, "validation": 16, "test": 32}
        self.model_config = load_json(self.model_dir / "config.json")
        validate_model(self.model_config)
        weights = sorted(self.model_dir.glob("*.safetensors"))
        if not weights:
            raise ValueError("No local safetensors weights found.")
        index = self.model_dir / "model.safetensors.index.json"
        if index.exists():
            required = set(load_json(index)["weight_map"].values())
            if not required <= {p.name for p in weights}:
                raise ValueError("Local model is missing one or more weight shards.")
        print("Fingerprinting local 7B weights and tokenizer...", flush=True)
        files = sorted({*weights, *self.model_dir.glob("*.json"), *self.model_dir.glob("*.txt")})
        config = {
            "experiment": "qwen2.5-7b-fresh-allocation-v1", "model_path": str(self.model_dir),
            "model_files_sha256": {p.name: sha256(p) for p in files},
            "hub_revision": None, "hub_revision_independently_verified": False,
            "dataset_revision": DATASET_REVISION, "seed": 42, "counts": self.counts,
            "sequence_tokens": SEQUENCE, "prefix_tokens": PREFIX, "chunk_tokens": self.chunk_tokens,
            "sdpa_backend": args.sdpa_backend, "numerics": "stable",
            "logits_precision": args.logits_precision,
            "source_hashes": {name: sha256(ROOT / "src" / name)
                              for name in (*SOURCE_FILES, "server_scoring.py")},
            "runner_sha256": sha256(__file__),
            "diagnostic_runner_sha256": sha256(ROOT / "scripts/run_interaction_diagnostic.py"),
        }
        freeze_json(self.root / "run-config.json", config)
        self.protocol_id = digest(config)
        self.config = config
        # Device/software settings are locked separately so prepare needs no GPU.
        self.runtime = runtime
        environment_path = self.root / "environment.json"
        if runtime is not None and environment_path.exists():
            saved = load_json(environment_path)
            if saved.get("protocol_id") != self.protocol_id or saved.get("runtime") != runtime:
                raise ValueError("GPU/software settings changed; use a new output directory.")
        self._scorer = None
        self._smoke_passed = False

    def windows(self, split):
        if split not in self.counts:
            raise ValueError("Unknown data split.")
        if split == "test":
            if not (self.root / CORE_LOCK).exists() or not (self.root / TEST_LOCK).exists():
                raise ValueError("Test windows require frozen policies and a test-start lock.")
            self.load_plan_file(CORE_LOCK)
            self.load_plan_file(TEST_LOCK)
        path = self.root / f"windows_{split}.json"
        if path.exists():
            record = load_json(path)
            if record.get("protocol_id") != self.protocol_id:
                raise ValueError("Saved windows belong to another experiment.")
            windows = record["windows"]
            validate_windows(windows, split, self.counts[split], self.model_config["vocab_size"])
            if record.get("windows_digest") != digest(windows):
                raise ValueError("Saved token windows have been modified.")
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True, use_fast=True)
            windows = select_windows(_split_rows(split), split,
                                     lambda text: tokenizer.encode(text, add_special_tokens=False),
                                     self.counts[split], SEQUENCE, 42)
            validate_windows(windows, split, self.counts[split], self.model_config["vocab_size"])
            freeze_json(path, {"protocol_id": self.protocol_id, "windows_digest": digest(windows),
                               "windows": windows})
        return windows

    def scorer(self):
        if self.runtime is None:
            raise RuntimeError("prepare does not load a model; launch other stages through run_gpu0.sh.")
        if self._scorer is None:
            from src.server_scoring import ServerQwenScorer

            print("Loading Qwen2.5-7B: FP16 decoder/KV, "
                  f"{self.args.logits_precision} output projection...", flush=True)
            # No 1.5B Hub revision is supplied for the local 7B model.
            self._scorer = ServerQwenScorer(str(self.model_dir), None, PREFIX, self.chunk_tokens,
                                           device="cuda:0", logits_precision=self.args.logits_precision)
            freeze_json(self.root / "environment.json", {
                "protocol_id": self.protocol_id, "runtime": self.runtime,
                "scorer": self._scorer.environment(),
            })
        return self._scorer

    def check_gpu(self, budget):
        budget.check()
        if not self._smoke_passed:
            checked_smoke(self.scorer(), self.windows("train")[0]["tokens"], self.root,
                          self.protocol_id, self.args.sdpa_backend, "stable")
            self._smoke_passed = True


def search(ws, budget):
    if (ws.root / CORE_LOCK).exists():
        return load_core(ws)[0]
    if (ws.root / TEST_LOCK).exists():
        raise ValueError("Cannot select policies after opening test.")
    effects, profile_cost = merge_profiles(ws)
    independent, sensitivity, interaction = rank_candidates(effects)
    plan = {
        "protocol_id": ws.protocol_id, "independent": independent.to_json(),
        "prepare_optional_c": False,
        "sensitivity_candidates": [p.to_json() for p in sensitivity],
        "interaction_candidates": [p.to_json() for p in interaction],
        "effects": {str(k): v for k, v in effects.items()}, "profile_cost": profile_cost,
    }
    freeze_json(ws.root / SEARCH_PLAN, plan)
    ws.check_gpu(budget)
    cache = ScoreCache(ws, "validation", "core_validation")
    means = _candidate_means(cache, [independent, *sensitivity, *interaction], budget)
    policies = {"independent": independent,
                "sensitivity": best_policy(independent, sensitivity, means),
                "interaction": best_policy(independent, interaction, means)}
    locked = {
        "protocol_id": ws.protocol_id, "search_plan_id": digest(plan), "prepare_optional_c": False,
        "policies": {k: p.to_json() for k, p in policies.items()},
        "candidates": {"sensitivity": plan["sensitivity_candidates"],
                       "interaction": plan["interaction_candidates"]},
        "validation_nll": {p.key: nll for p, nll in means.items()},
        "environment": cache.environment, "validation_cost": _cost(cache, means),
        "profile_cost": {**profile_cost, "sensitivity_nominal_conditions": 57,
                         "interaction_nominal_conditions": 85},
        "proposal_overlap": len(set(sensitivity) & set(interaction)),
    }
    freeze_json(ws.root / CORE_LOCK, locked)
    print(f"Locked 7B-derived policies: {ws.root / CORE_LOCK}", flush=True)
    return locked


def diagnose(ws, budget, rank):
    lock, _ = load_core(ws)
    policies = policies_for(lock, rank)
    ws.check_gpu(budget)
    cache = ScoreCache(ws, "validation", "core_validation")
    unique = {p: cache.evaluate(p, budget) for p in dict.fromkeys(policies.values())}
    ids = [w["id"] for w in cache.windows]
    rows = {(label, wid): {"nll_sum": unique[p][wid].nll_sum}
            for label, p in policies.items() for wid in ids}
    result = summarize(rows, ids, True)
    result.update(protocol_id=ws.protocol_id, candidate_rank=rank, split="validation",
                  model_path=str(ws.model_dir), policies={k: p.to_json() for k, p in policies.items()},
                  window_ids=ids, environment=cache.environment,
                  scope="Exploratory 7B swap interaction; candidates were selected using these validation documents.")
    output = ws.root / "diagnostics" / f"rank{rank}"
    save_json(output / "results.json", result)
    save_csv(output / "document_scores.csv", ("condition", "window_id", "nll_sum", "n_tokens"),
             [{"condition": label, "window_id": wid, "nll_sum": rows[(label, wid)]["nll_sum"],
               "n_tokens": SCORED} for label in policies for wid in ids])
    print(f"7B swap interaction: {result['contrasts']['swap_interaction']}; saved to {output}", flush=True)


def run_stage(ws, args, budget):
    if args.stage == "prepare":
        ws.windows("train")
        ws.windows("validation")
        print("Prepared train/validation only. No GPU model loaded and no test data read.")
        return
    ws.check_gpu(budget)
    if args.stage == "smoke":
        return
    if args.stage in ("profile", "all"):
        runners = (args.runner,) if args.runner else range(1, 5)
        for runner in runners:
            run_profile(ws, runner, budget, smoke=False)
    if args.stage in ("search", "all"):
        search(ws, budget)
    if args.stage in ("diagnose", "all"):
        diagnose(ws, budget, args.candidate_rank)
    if args.stage in ("test", "all"):
        run_test(ws, budget, mode="A+B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "smoke", "profile", "search", "diagnose", "test", "all"), default="smoke")
    parser.add_argument("--model-dir", type=Path, default=Path("/data/LLMs/Qwen2.5-7B"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/qwen7b_fresh")
    parser.add_argument("--train-documents", type=int, choices=(4, 8), default=8)
    parser.add_argument("--chunk-tokens", type=int, choices=(64, 128), default=128)
    parser.add_argument("--sdpa-backend", choices=("math", "auto"), default="math")
    parser.add_argument("--logits-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--runner", type=int, choices=(1, 2, 3, 4), help="Profile just this layer shard.")
    parser.add_argument("--candidate-rank", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--max-gpu-minutes", type=float, default=0)
    args = parser.parse_args()
    if args.runner and args.stage != "profile":
        parser.error("--runner is only supported with --stage profile.")
    budget = RunBudget(args.max_gpu_minutes)
    uuid = None
    if args.stage != "prepare":
        uuid = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        if not uuid.startswith("GPU-") or "\n" in uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
            parser.error("Launch through: bash scripts/run_gpu0.sh python -u scripts/run_qwen7b.py ...")
    import torch
    import transformers
    from importlib.metadata import version

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("Install requirements-server.txt in the active CUDA Python environment.")
    if uuid and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Exactly one visible GPU (physical GPU 0) is required.")
    with precision_context("stable"), attention_context(args.sdpa_backend):
        runtime = None
        if uuid:
            runtime = {"gpu_uuid": uuid, "numerical_settings": numerical_settings(),
                       "driver": subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                                                          "--format=csv,noheader"], text=True).strip(),
                       "packages": {n: version(n) for n in ("torch", "transformers", "huggingface-hub", "tokenizers", "pyarrow")}}
        ws = ServerWorkspace(args, runtime)
        try:
            run_stage(ws, args, budget)
        except PauseRun as error:
            print(f"Paused: {error} Resume with the same command and output directory.", flush=True)
            raise SystemExit(75)


if __name__ == "__main__":
    main()
