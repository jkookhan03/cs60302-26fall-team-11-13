"""Single-GPU Linux entry point; no Colab or Drive dependency."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
from time import monotonic

from .allocation import Policy, best_policy
from .model_config import MODELS, model_spec
from .records import (PREFIX, SCORED, SEQUENCE, RunBudget, PauseRun, ScoreCache, Workspace, average_nll, digest,
                      freeze_json, load_json, save_csv, save_json)


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "prepare", "smoke", "pilot", "profile", "merge",
                                     "validate", "optional-c", "test", "run09", "report", "all"))
    p.add_argument("--model", choices=MODELS, default="llama32-1b")
    p.add_argument("--revision", help="40-character HF commit SHA; defaults to the verified pinned snapshot")
    p.add_argument("--model-path", help="Existing model directory; model identity/revision remain required")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--output", type=Path, help="Output base; isolated full/ and pilot/ children are used")
    p.add_argument("--chunk-tokens", type=int, choices=(64, 128), default=128)
    p.add_argument("--max-minutes", type=float, default=0)
    p.add_argument("--prepare-c", action="store_true", help="Pause before test until optional C is completed or skipped")
    p.add_argument("--response-file", type=Path)
    p.add_argument("--llm-model", default="")
    p.add_argument("--llm-attempt", type=int, choices=(1, 2), default=1)
    p.add_argument("--skip-c", action="store_true")
    p.add_argument("--pilot-layers", type=int, nargs="+", default=[0, 1])
    p.add_argument("--allow-transformers-version", action="store_true",
                   help="Explicitly allow a version other than 4.57.1; recorded in environment metadata")
    return p


def package_environment():
    import os
    import torch

    packages = {}
    for name in ("torch", "transformers", "huggingface-hub", "tokenizers", "pyarrow", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages,
            "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "visible_gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                            if torch.cuda.is_available() else [],
            "transformers_reference": "4.57.1"}


def local_artifacts(spec):
    """Content fingerprints protect resume when an arbitrary local directory is used."""
    if not spec.model_path:
        return None
    path = Path(spec.model_path)
    files = sorted(p for p in path.iterdir() if p.is_file() and (
        p.suffix in {".json", ".safetensors", ".model"} or p.name.startswith("pytorch_model")))
    fingerprints = {}
    for file in files:
        h = sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                h.update(block)
        fingerprints[file.name] = h.hexdigest()
    if not any(name.endswith(".safetensors") for name in fingerprints):
        raise ValueError("Local model path must include safetensors weights.")
    return fingerprints


def prepare_environment(args, spec, root):
    from transformers import AutoConfig

    env = package_environment()
    save_json(root / "environment.json", env)
    if env["packages"]["transformers"] != "4.57.1" and not args.allow_transformers_version:
        raise ValueError("Use Transformers 4.57.1, or explicitly pass --allow-transformers-version and record the deviation.")
    config = AutoConfig.from_pretrained(spec.source, revision=spec.revision,
                                       local_files_only=spec.local_files_only)
    geometry = spec.validate_config(config)
    record = {"identity": spec.identity(), "geometry": geometry,
              "hf_configuration": config.to_dict(), "local_artifacts": local_artifacts(spec)}
    freeze_json(root / "model.json", record)
    # Transport-dependent fields in config are already isolated by the frozen model record.
    print(json.dumps({"model": spec.model_id, "revision": spec.revision,
                      "geometry": geometry, "environment": env}, indent=2))
    return env


def memory_budget(scorer, policy, sequence_tokens=SEQUENCE):
    """Theoretical packed payload + FP16 scales, not QDQ simulator GPU storage."""
    spec = scorer.model_spec
    quantized_ids = {id(linear.weight) for layer in scorer._linears for linear in layer}
    excluded = sum(p.numel() * 2 for p in scorer.model.parameters() if id(p) not in quantized_ids)
    weight_payload = weight_scales = 0
    for bits, linears in zip(policy.w, scorer._linears, strict=True):
        count = sum(linear.weight.numel() for linear in linears)
        weight_payload += count * bits // 8
        weight_scales += 0 if bits == 16 else count // spec.weight_group_size * 2
    kv_payload = sum(2 * spec.kv_heads * spec.head_dim * sequence_tokens * bits // 8 for bits in policy.kv)
    kv_scales = sum(0 if bits == 16 else 2 * spec.kv_heads * sequence_tokens * 2 for bits in policy.kv)
    return {"weight_payload_bytes": weight_payload, "weight_scale_bytes": weight_scales,
            "excluded_fp16_bytes": excluded, "kv_payload_bytes": kv_payload, "kv_scale_bytes": kv_scales,
            "sequence_tokens": sequence_tokens, "batch_size": 1,
            "total_theoretical_bytes": weight_payload + weight_scales + excluded + kv_payload + kv_scales,
            "scope": "packed theoretical storage; QDQ computation/cache actually remain FP16"}


def export_costs(ws):
    """Distinct method accounting with physical measurements separated from nominal cost."""
    from .allocation import _effect_columns
    from .layer_profile import PROFILE_FIELDS
    from .records import read_csv

    path = ws.root / "policies.json"
    if not path.exists():
        return
    core = ws.load_plan_file("policies.json")
    effects = ws.load_plan_file("search_plan.json")["effects"]
    sw, skv, inter = _effect_columns({int(i): x for i, x in effects.items()})
    independent = Policy.from_json(core["policies"]["independent"])
    rows = []
    for method in ("sensitivity", "interaction"):
        for rank, raw in enumerate(core["candidates"][method], 1):
            policy = Policy.from_json(raw)
            sensitivity = math.fsum([sw[i] for i, b in enumerate(policy.w) if b == 8] +
                                                [skv[i] for i, b in enumerate(policy.kv) if b == 8])
            interaction = math.fsum(inter[i] for i in range(ws.n_layers)
                                                 if policy.w[i] == policy.kv[i] == 8)
            rows.append({"method": method, "rank": rank, "policy_key": policy.key,
                         "sensitivity_score": sensitivity, "interaction_score": sensitivity + interaction,
                         "validation_nll": core["validation_nll"][policy.key],
                         "selected": policy == Policy.from_json(core["policies"][method])})
    save_csv(ws.root / "candidate_rankings.csv", tuple(rows[0]), rows)
    profiles = [row for runner in ws.profile_ranges
                for row in read_csv(ws.root / f"profile_{runner:02d}.csv", PROFILE_FIELDS)]
    nominal = {"independent": 1 + 2 * ws.n_layers, "sensitivity": 1 + 2 * ws.n_layers,
               "interaction": 1 + 3 * ws.n_layers}
    methods = {}
    for method, conditions in nominal.items():
        policies = [independent] if method == "independent" else list(dict.fromkeys([
            independent, *(Policy.from_json(x) for x in core["candidates"][method])]))
        methods[method] = {"nominal_unique_profiling_conditions": conditions,
                           "nominal_profiling_document_evaluations": conditions * ws.counts["train"],
                           "validation_document_evaluations": 0 if method == "independent" else len(policies) * ws.counts["validation"],
                           "selected_policy_key": Policy.from_json(core["policies"][method]).key}
    save_json(ws.root / "allocation_cost.json", {"methods": methods,
              "physical_profile_document_evaluations": sum(r["reused"] == "0" for r in profiles),
              "physical_profile_scoring_seconds": sum(float(r["seconds"]) for r in profiles),
              "physical_validation": core["validation_cost"],
              "scope": "nominal method costs share measurements; physical counts include probes and resume repeats"})


def pilot(ws, budget):
    """Partial profiling plus a small locked validation/test exercise; never formal A/B."""
    from .layer_profile import run_profile

    ws.check_gpu(budget)
    run_profile(ws, 1, budget, smoke=False)
    bits = tuple(4 if i % 2 == 0 else 8 for i in range(ws.n_layers))
    incumbent = Policy(bits, bits)
    alternative = Policy((bits[1], bits[0], *bits[2:]), bits)
    freeze_json(ws.root / "pilot_candidates.json", {"protocol_id": ws.protocol_id,
                "candidates": [p.to_json() for p in (incumbent, alternative)],
                "purpose": "I/O, partial profiling, validation, locks and held-out scoring only"})
    validation = ScoreCache(ws, "validation", "pilot_validation")
    means = {p: average_nll(validation.evaluate(p, budget)) for p in (incumbent, alternative)}
    chosen = best_policy(incumbent, [alternative], means)
    freeze_json(ws.root / "pilot_test_lock.json", {"protocol_id": ws.protocol_id, "policy": chosen.to_json()})
    test = ScoreCache(ws, "test", "pilot_test")
    scores = test.evaluate(chosen, budget)
    save_json(ws.root / "pilot_results.json", {"pilot": True, "protocol_id": ws.protocol_id,
              "profiled_layers": list(ws.profile_ranges[1]), "policy": chosen.to_json(),
              "validation_nll": {p.key: value for p, value in means.items()}, "test_nll": average_nll(scores),
              "environment": test.environment, "theoretical_memory": memory_budget(ws.scorer(), chosen),
              "not_formal_experiments": True})


def execute(args, root):
    import torch
    from .layer_profile import merge_profiles, run_profile
    from .pipeline import run_optional, run_search, run_test
    from .followup import run_fresh

    spec = model_spec(args.model, args.revision, args.model_path, args.local_files_only)
    freeze_json(root / "run_mode.json", {"pilot": args.stage == "pilot", "model": spec.identity(),
                                        "chunk_tokens": args.chunk_tokens})
    env = prepare_environment(args, spec, root)
    if (args.stage not in {"prepare", "merge", "report"}
            and not (args.stage == "optional-c" and (args.skip_c or not args.response_file))
            and not torch.cuda.is_available()):
        raise RuntimeError("CUDA unavailable in this process. Run the same command in your GPU terminal; no GPU measurements were made.")
    if args.stage == "preflight":
        return
    ws = Workspace(root, chunk_tokens=args.chunk_tokens, model_spec=spec, single_gpu=True,
                   pilot=args.stage == "pilot", profile_layers=args.pilot_layers if args.stage == "pilot" else None)
    freeze_json(root / "protocol.json", {"protocol_id": ws.protocol_id, "model": spec.identity(),
                "documents": ws.counts, "sequence_tokens": SEQUENCE, "prefix_tokens": PREFIX,
                "scored_tokens": SCORED, "chunk_tokens": args.chunk_tokens, "seed": 42,
                "dtype": "float16", "attention_backend": "sdpa", "batch_size": 1,
                "bootstrap_resamples": 5000, "bootstrap_seed": 42, "pilot": ws.pilot})
    budget = RunBudget(args.max_minutes)
    if args.stage == "prepare":
        return
    if args.stage == "smoke":
        ws.check_gpu(budget)
        save_json(root / "theoretical_memory.json", {"fp16": memory_budget(ws.scorer(), ws.fp16),
                  "mixed": memory_budget(ws.scorer(), Policy(tuple([4, 8] * (ws.n_layers // 2)),
                                                               tuple([8, 4] * (ws.n_layers // 2))))})
        return
    if args.stage == "pilot":
        pilot(ws, budget)
        return
    if args.stage in {"profile", "all"}:
        run_profile(ws, 1, budget)
    if args.stage == "merge":
        merge_profiles(ws)
    if args.stage in {"validate", "all"}:
        started = monotonic()
        run_search(ws, budget, prepare_optional_c=args.prepare_c)
        # Real CPU search/scoring elapsed time is separate from nominal evaluation count.
        with (root / "allocation_invocations.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"stage": "validate", "seconds": monotonic() - started}) + "\n")
        export_costs(ws)
    if args.stage == "optional-c" or (args.stage == "all" and args.prepare_c):
        if args.stage == "all" and (root / "optional_c_policy.json").exists():
            pass
        elif not args.response_file and not args.skip_c:
            print(f"Optional C pending: send {root / 'optional_c_prompt.txt'} to your LLM, then use optional-c --response-file ... --llm-model ... or --skip-c.")
            return
        else:
            response = args.response_file.read_text(encoding="utf-8") if args.response_file else ""
            run_optional(ws, budget, args.llm_model, response, attempt=args.llm_attempt, skip=args.skip_c)
    if args.stage in {"test", "all"}:
        result = run_test(ws, budget)
        saved = load_json(result / "results.json")
        save_json(root / "theoretical_memory.json", {
            name: memory_budget(ws.scorer(), Policy.from_json(score["policy"]))
            for name, score in saved["scores"].items()
        })
        save_csv(result / "perplexity_summary.csv", ("condition", "nll", "perplexity"),
                 [{"condition": label, "nll": value["nll"], "perplexity": math.exp(value["nll"])}
                  for label, value in saved["scores"].items()])
        print(f"Final A/B results: {result}")
    if args.stage in {"run09", "all"}:
        print(f"Run 09 results: {run_fresh(ws, budget)}")
    if args.stage == "report":
        complete = ws.load_plan_file("test_completed.json")
        from .report import restore_report
        output = root / "results" / "main" / complete["cache_signature"]
        restore_report(output, load_json(output / "results.json"))
        export_costs(ws)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.response_file and not args.llm_model.strip() and not args.skip_c:
        p.error("--response-file requires --llm-model so C's provenance can be recorded")
    base = args.output or Path("results") / args.model
    root = base / ("pilot" if args.stage == "pilot" else "full")
    root.mkdir(parents=True, exist_ok=True)
    logfile = root / "logs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + args.stage + ".log")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a", encoding="utf-8") as handle, redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
        try:
            execute(args, root)
        except PauseRun as exc:
            print(f"Paused safely: {exc}")
            return 0
        except Exception as exc:
            # Never dump credentials, HTTP headers, environment variables or full exceptions from HF.
            print(f"{type(exc).__name__}: stage {args.stage} failed. See diagnostics below.")
            if isinstance(exc, (ValueError, RuntimeError, FileNotFoundError)):
                print(str(exc))
            else:
                print("Model/data access or dependency failure. Check HF login, cached artifacts and package versions.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
