"""Separate, resumable C / Run 09 / Run 10 extensions of a completed 7B run."""

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_interaction_diagnostic import attention_context, checked_smoke, numerical_settings, precision_context, sha256
from scripts.run_qwen7b import ServerWorkspace, validate_windows
from src.allocation import Policy, best_policy, llm_prompt, paired_ci, parse_llm_candidates
from src.pipeline import load_core
from src.records import PREFIX, SCORED, SEQUENCE, PauseRun, RunBudget, digest, freeze_json, load_json, save_csv, save_json
from src.windows import _selection_digest, _split_rows, iter_documents

FIELDS = ("run_id", "policy", "window_id", "nll_sum", "n_tokens", "seconds", "source")


def fresh_windows(rows, tokenize, excluded, count=32, seed=20261202):
    """Exclude whole profiling articles, then apply the shared deterministic rule."""
    docs = sorted((x for x in iter_documents(rows, "train") if x[0] not in excluded),
                  key=lambda x: (_selection_digest(seed, "article", x[0]), x[0]))
    result = []
    for doc, text in docs:
        tokens = tokenize(text)
        n = len(tokens) - SEQUENCE + 1
        if n <= 0:
            continue
        start = int.from_bytes(_selection_digest(seed, "offset", doc), "big") % n
        result.append({"id": f"{doc}:{start:06d}", "document_id": doc, "start": start,
                       "tokens": tokens[start:start + SEQUENCE]})
        if len(result) == count:
            return result
    raise ValueError(f"Only {len(result)} unused eligible articles; need {count}.")


def ablation_policies(core):
    independent = Policy.from_json(core["policies"]["independent"])
    candidates = [Policy.from_json(x) for x in core["candidates"]["interaction"]]
    chosen = min(candidates, key=lambda p: (core["validation_nll"][p.key], p.w, p.kv))
    p09 = {"independent": independent,
           "sensitivity_round1": Policy.from_json(core["policies"]["sensitivity"]),
           "interaction_round1": Policy.from_json(core["policies"]["interaction"]),
           "interaction_surrogate_only": candidates[0]}
    p10 = {"formula_only": candidates[0], "candidates_only": chosen, "independent": independent}
    return p09, p10, candidates.index(chosen) + 1


def read_score_rows(path, run_id, ids, inherited=False):
    result = {}
    if not path.exists():
        return result
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not inherited and tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Invalid score columns: {path}")
        for row in reader:
            key = (row["policy"], row["window_id"])
            nll, seconds = float(row["nll_sum"]), float(row["seconds"])
            tag = row["protocol_id"] if inherited else row["run_id"]
            if (tag != run_id or key in result or key[1] not in ids
                    or not re.fullmatch(r"w_[48f]{28}__kv_[48f]{28}", key[0])
                    or int(row["n_tokens"]) != SCORED
                    or not math.isfinite(nll) or nll < 0 or not math.isfinite(seconds) or seconds < 0):
                raise ValueError(f"Incompatible, duplicated or invalid score in {path}")
            if not inherited and row["source"] not in ("base", "followup"):
                raise ValueError(f"Unknown score provenance in {path}")
            result[key] = row
    return result


def export_report(output, run_id, policies, rows, windows, comparisons, metadata):
    ids = [w["id"] for w in windows]
    values = {name: [float(rows[(p.key, wid)]["nll_sum"]) / SCORED for wid in ids]
              for name, p in policies.items()}
    scores = {name: {"nll": math.fsum(v)/len(v), "policy": policies[name].to_json(),
                     "n_documents": len(v), "n_tokens": len(v)*SCORED}
              for name, v in values.items()}
    contrasts = {}
    for name, (left, right) in comparisons.items():
        delta = [a-b for a, b in zip(values[left], values[right])]
        same = policies[left] == policies[right]
        lo, hi = (0.0, 0.0) if same else paired_ci(delta)
        contrasts[name] = {"estimate": math.fsum(delta)/len(delta), "low": lo, "high": hi,
                           "same_policy": same, "left": left, "right": right,
                           "document_differences": delta}
    keys = {(p.key, wid) for p in policies.values() for wid in ids}
    cost = {"unique_policies": len(set(policies.values())), "document_scores": len(keys),
            "inherited_base_scores": sum(rows[k]["source"] == "base" for k in keys),
            "followup_measured_scores": sum(rows[k]["source"] != "base" for k in keys),
            "measured_seconds": math.fsum(float(rows[k]["seconds"]) for k in keys),
            "scope": "Scores referenced by this report; shared between run09/run10, not additive costs."}
    output.mkdir(parents=True, exist_ok=True)
    result = {"run_id": run_id, "scores": scores, "contrasts": contrasts, "cost": cost, **metadata}
    save_csv(output / "summary.csv", ("condition", "nll", "ppl", "n_documents"),
             [{"condition": k, "nll": s["nll"], "ppl": math.exp(s["nll"]), "n_documents": len(ids)}
              for k, s in scores.items()])
    save_csv(output / "contrasts.csv", ("contrast", "estimate", "low", "high", "same_policy"),
             [{"contrast": k, **{f: v[f] for f in ("estimate", "low", "high", "same_policy")}}
              for k, v in contrasts.items()])
    save_csv(output / "document_scores.csv", ("condition", "policy", "window_id", "nll_sum", "n_tokens", "source"),
             [{"condition": label, **{f: rows[(p.key, wid)][f]
                for f in ("policy", "window_id", "nll_sum", "n_tokens", "source")}}
              for label, p in policies.items() for wid in ids])
    save_json(output / "results.json", result)
    # Scientific figures use the shared noninteractive plotting implementation.
    from src.report import _plot
    _plot(output / "comparison.png", metadata["title"], scores,
          [(k, k.replace('_', ' ')) for k in scores], contrasts,
          [(k, k.replace('_', ' ')) for k in contrasts])
    freeze_json(output / "completed.json", {"run_id": run_id, "policy_digest": digest({k:p.to_json() for k,p in policies.items()}),
                                            "windows_digest": digest(windows)})
    print(f"Saved {output}", flush=True)
    for name, d in contrasts.items():
        print(f"  {name}: {d['estimate']:+.6f} [{d['low']:+.6f}, {d['high']:+.6f}] same_policy={d['same_policy']}")
    return result


class Followups:
    def __init__(self, base, root, runtime, fresh_seed=20261202):
        self.base = base
        self.root = Path(root).resolve()
        if self.root == base.root or self.root in base.root.parents or base.root in self.root.parents:
            raise ValueError("Use a separate sibling output directory, outside the original A/B run.")
        self.root.mkdir(parents=True, exist_ok=True)
        self.runtime = runtime
        self.core, self.core_policies = load_core(base)
        self.plan = base.load_plan_file("search_plan.json")
        if digest(self.plan) != self.core["search_plan_id"]:
            raise ValueError("Search plan does not match the frozen policies.")
        completed = base.load_plan_file("test_completed.json")
        started = base.load_plan_file("test_started.json")
        if (completed["test_input_id"] != digest(started)
                or started["input_locks"]["B"] != digest(self.core)):
            raise ValueError("Original A/B completion and policy locks do not agree.")
        self.original_environment = load_json(base.root / "environment.json")
        if self.original_environment["protocol_id"] != base.protocol_id:
            raise ValueError("Original environment belongs to another run.")
        self.signature = digest(self.original_environment["scorer"])[:16]
        if self.signature != completed["cache_signature"]:
            raise ValueError("Original score environment does not match completion.")
        required = ["policies.json", "search_plan.json", "test_started.json", "test_completed.json", "environment.json",
                    "windows_train.json", "windows_validation.json", "windows_test.json",
                    f"scores/validation_{self.signature}.csv", f"scores/test_{self.signature}.csv"]
        config = {"version": 1, "base_protocol_id": base.protocol_id, "base_root": str(base.root),
                  "base_files_sha256": {name: sha256(base.root / name) for name in required},
                  "runner_sha256": sha256(__file__), "fresh_documents": 32, "fresh_seed": fresh_seed,
                  "c_scope": "Post-hoc follow-up on the already evaluated original test articles.",
                  "ablation_scope": "Run09/10 policies locked together before fresh 7B article scoring."}
        freeze_json(self.root / "run-config.json", config)
        self.run_id = digest(config)
        self.fresh_seed = fresh_seed
        self._ready = False

    def prepare(self):
        p09, p10, rank = ablation_policies(self.core)
        freeze_json(self.root / "ablations-lock.json", {
            "run_id": self.run_id, "core_lock_id": digest(self.core), "selected_rank_without_incumbent": rank,
            "run09": {k:p.to_json() for k,p in p09.items()}, "run10": {k:p.to_json() for k,p in p10.items()},
            "selection_rule": "Candidates-only: minimum frozen validation NLL, ties by W then KV; no independent option.",
            "locked_before_fresh_scores": True,
        })
        effects = {int(k):v for k,v in self.plan["effects"].items()}
        prompt = llm_prompt(effects, self.core_policies["independent"]).replace("Qwen2.5-1.5B", "Qwen2.5-7B")
        prompt_lock = {"run_id": self.run_id, "prompt": prompt, "input_scope": "Train sensitivities and train-derived independent map only."}
        freeze_json(self.root / "c-prompt.json", prompt_lock)
        text_path = self.root / "c_prompt.txt"
        if text_path.exists() and text_path.read_text() != prompt:
            raise ValueError("The C prompt text has changed.")
        if not text_path.exists():
            text_path.write_text(prompt)
        print(f"C prompt: {text_path}")
        print(f"7B Run10 selects interaction rank {rank}; formula == candidates-only: {p10['formula_only'] == p10['candidates_only']}")
        return p09, p10

    def fresh(self):
        lock = load_json(self.root / "ablations-lock.json")
        if lock["run_id"] != self.run_id:
            raise ValueError("Ablation policies must be locked before selecting fresh windows.")
        excluded = {w["document_id"] for w in self.base.windows("train")}
        path = self.root / "fresh_windows.json"
        if path.exists():
            record = load_json(path)
            windows = record["windows"]
            if (record["run_id"] != self.run_id or record["policy_lock_id"] != digest(lock)
                    or record["windows_digest"] != digest(windows)):
                raise ValueError("Fresh-window lock is incompatible or modified.")
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(self.base.model_dir), local_files_only=True, use_fast=True)
            windows = fresh_windows(_split_rows("train"),
                                    lambda t: tokenizer.encode(t, add_special_tokens=False), excluded, seed=self.fresh_seed)
            record = {"run_id": self.run_id, "policy_lock_id": digest(lock), "windows_digest": digest(windows),
                      "excluded_profile_documents": sorted(excluded), "windows": windows,
                      "source": "Unused articles from official WikiText-2 train, not the official test split."}
        validate_windows(windows, "train", 32, self.base.model_config["vocab_size"])
        if excluded & {w["document_id"] for w in windows}:
            raise ValueError("Fresh articles overlap the 7B train profile.")
        freeze_json(path, record)
        return windows

    def ready(self, budget):
        budget.check()
        if self._ready:
            return
        if self.runtime is None or self.runtime != self.original_environment["runtime"]:
            raise ValueError("Follow-ups must use the exact original GPU/software/numerical settings.")
        scorer = self.base.scorer()
        if scorer.environment() != self.original_environment["scorer"]:
            raise ValueError("Scorer environment changed; do not mix with archived A/B scores.")
        checked_smoke(scorer, self.base.windows("train")[0]["tokens"], self.root, self.run_id,
                      self.base.args.sdpa_backend, "stable")
        self._ready = True

    def evaluate(self, split, policies, windows, budget):
        self.ready(budget)
        ids = {w["id"] for w in windows}
        path = self.root / "scores" / f"{split}.csv"
        rows = read_score_rows(path, self.run_id, ids)
        inherited = {}
        if split in ("validation", "test"):
            source = self.base.root / "scores" / f"{split}_{self.signature}.csv"
            inherited = read_score_rows(source, self.base.protocol_id, ids, inherited=True)
        scorer = self.base.scorer()
        for policy in dict.fromkeys(policies.values()):
            pending = []
            for window in windows:
                key = (policy.key, window["id"])
                if key in rows:
                    continue
                if key in inherited:
                    original = inherited[key]
                    rows[key] = dict(run_id=self.run_id, policy=policy.key, window_id=key[1],
                                     nll_sum=original["nll_sum"], n_tokens=SCORED, seconds=0.0, source="base")
                else:
                    pending.append(window)
            if pending:
                budget.check()
                started = monotonic()
                scorer.apply_policy(policy.w, policy.kv)
                switch_seconds = monotonic()-started
                for window in pending:
                    budget.check()
                    started = monotonic()
                    nll, count = scorer.score(window["tokens"])
                    seconds = monotonic()-started + switch_seconds
                    switch_seconds = 0.0
                    if count != SCORED or not math.isfinite(nll) or nll < 0:
                        raise ValueError("Invalid document score.")
                    key = (policy.key, window["id"])
                    rows[key] = dict(run_id=self.run_id, policy=policy.key, window_id=key[1],
                                     nll_sum=nll, n_tokens=count, seconds=seconds, source="followup")
                    save_csv(path, FIELDS, list(rows.values()))
                    print(f"{split}: {key[1]} NLL={nll/count:.6f}", flush=True)
            save_csv(path, FIELDS, list(rows.values()))
        return rows

    def run_ablation(self, stage, budget):
        p09, p10 = self.prepare()
        policies = p09 if stage == "run09" else p10
        windows = self.fresh()
        freeze_json(self.root / stage / "started.json", {"run_id": self.run_id,
                    "policy_lock_id": digest(load_json(self.root / "ablations-lock.json")), "windows_digest": digest(windows)})
        rows = self.evaluate("fresh", policies, windows, budget)
        comparisons = ({"surrogate_minus_hybrid_round1": ("interaction_surrogate_only", "interaction_round1"),
                        "sensitivity_minus_independent": ("sensitivity_round1", "independent")} if stage == "run09" else
                       {"validation_reranking": ("formula_only", "candidates_only"),
                        "independent_fallback": ("candidates_only", "independent"),
                        "total_formula_minus_independent": ("formula_only", "independent")})
        return export_report(self.root / stage, self.run_id, policies, rows, windows, comparisons, {
            "title": f"Qwen2.5-7B {stage}", "scope": "Fresh relative to the 7B profile; Run09/10 share these 32 articles.",
            "policies_locked_before_fresh_scores": True, "source_split": "train",
            "full_method_selected_independent": self.core_policies["interaction"] == self.core_policies["independent"],
            "environment": self.original_environment["scorer"],
            "limitations": ["This is a follow-up after original A/B results were inspected.",
                            "Run10 contrasts compare fixed policies; independent_fallback is not necessarily a benefit of the full method.",
                            "Identical policies give an exact zero contrast, not evidence of independence.",
                            "Low-bit serial/chunk sensitivity remains unresolved; chunk and output precision are fixed."]})

    def proposal(self, response_path=None, model=None, attempt=1):
        self.prepare()
        path = self.root / "c-response.json"
        if path.exists():
            record = load_json(path)
            if record["run_id"] != self.run_id or record["prompt_id"] != digest(load_json(self.root / "c-prompt.json")):
                raise ValueError("C response belongs to another follow-up.")
            if response_path and (Path(response_path).read_text() != record["raw_response"] or model != record["llm_model"]):
                raise ValueError("A valid C response is already locked; do not replace it after evaluation.")
            candidates = parse_llm_candidates(record["raw_response"], self.core_policies["independent"])
            if [p.to_json() for p in candidates] != record["candidates"]:
                raise ValueError("Saved C candidates disagree with the raw response.")
            return candidates
        if response_path is None or not model or not model.strip():
            raise ValueError("C needs --llm-response response.json and --llm-model 'actual model/version/settings'. Use c_prompt.txt in a fresh chat.")
        raw = Path(response_path).read_text()
        rejected_path = self.root / "c-rejections.json"
        rejected = load_json(rejected_path) if rejected_path.exists() else []
        if attempt != len(rejected)+1 or attempt not in (1, 2):
            raise ValueError("Only an initial proposal and one constraint-only repair are allowed.")
        if any(x["llm_model"] != model or x["run_id"] != self.run_id for x in rejected):
            raise ValueError("Keep the same proposing model for a constraint-only repair.")
        record = {"run_id": self.run_id, "llm_model": model, "attempt": attempt, "raw_response": raw,
                  "prompt_id": digest(load_json(self.root / "c-prompt.json")),
                  "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                  "provenance": "User-supplied external LLM response; generation context is not independently verified."}
        try:
            candidates = parse_llm_candidates(raw, self.core_policies["independent"])
        except ValueError as error:
            save_json(rejected_path, rejected + [{**record, "error": str(error)}])
            raise
        freeze_json(path, {**record, "candidates": [p.to_json() for p in candidates]})
        return candidates

    def c_validate(self, budget, response_path=None, model=None, attempt=1):
        llm = self.proposal(response_path, model, attempt)
        formula = [Policy.from_json(x) for x in self.core["candidates"]["interaction"]]
        independent = self.core_policies["independent"]
        lock_path = self.root / "c-policies.json"
        if lock_path.exists():
            return self.c_lock()
        windows = self.base.windows("validation")
        candidates = list(dict.fromkeys([independent, *formula, *llm]))
        rows = self.evaluate("validation", {p.key:p for p in candidates}, windows, budget)
        means = {p:math.fsum(float(rows[(p.key,w["id"])]["nll_sum"])/SCORED for w in windows)/len(windows) for p in candidates}
        chosen = {"independent": independent, "formula_c": best_policy(independent, formula, means),
                  "llm_c": best_policy(independent, llm, means)}
        record = {"run_id": self.run_id, "response_id": digest(load_json(self.root / "c-response.json")),
                  "policies": {k:p.to_json() for k,p in chosen.items()},
                  "candidates": {"formula": [p.to_json() for p in formula], "llm": [p.to_json() for p in llm]},
                  "validation_nll": {p.key:v for p,v in means.items()},
                  "proposal_overlap": len(set(formula) & set(llm)),
                  "selection_rule": "Lowest validation NLL, prefer independent on a tie, then lexicographic W/KV."}
        freeze_json(lock_path, record)
        print(f"C policies locked; formula/LLM shortlist overlap={record['proposal_overlap']}/4")
        return record

    def c_lock(self):
        record = load_json(self.root / "c-policies.json")
        if record["run_id"] != self.run_id or record["response_id"] != digest(load_json(self.root / "c-response.json")):
            raise ValueError("C policy and response locks disagree.")
        llm = self.proposal()
        formula = [Policy.from_json(x) for x in self.core["candidates"]["interaction"]]
        base = self.core_policies["independent"]
        if record["candidates"] != {"formula":[p.to_json() for p in formula], "llm":[p.to_json() for p in llm]}:
            raise ValueError("C candidate lists changed.")
        union = {base, *formula, *llm}
        if set(record["validation_nll"]) != {p.key for p in union}:
            raise ValueError("C validation scores do not match the candidate union.")
        means = {p:float(record["validation_nll"][p.key]) for p in union}
        expected = {"independent":base, "formula_c":best_policy(base,formula,means), "llm_c":best_policy(base,llm,means)}
        if record["policies"] != {k:p.to_json() for k,p in expected.items()}:
            raise ValueError("C winners do not match the validation selection rule.")
        return record

    def c_test(self, budget):
        lock = self.c_lock()
        policies = {k:Policy.from_json(p) for k,p in lock["policies"].items()}
        freeze_json(self.root / "experiment_c" / "test-started.json", {"run_id":self.run_id,"c_lock_id":digest(lock)})
        windows = self.base.windows("test")
        rows = self.evaluate("test", policies, windows, budget)
        return export_report(self.root / "experiment_c", self.run_id, policies, rows, windows,
                             {"gain_C": ("formula_c", "llm_c"), "llm_minus_independent":("llm_c","independent")},
                             {"title":"Qwen2.5-7B optional C", "scope":"Post-hoc evaluation on the original 32 test articles; not a new untouched test.",
                              "proposal_overlap":lock["proposal_overlap"], "c_lock_id":digest(lock),
                              "llm_model":load_json(self.root / "c-response.json")["llm_model"],
                              "environment": self.original_environment["scorer"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "ablations", "run09", "run10", "c-validate", "c-test", "all"), default="prepare")
    parser.add_argument("--base-dir", type=Path, default=ROOT / "results/qwen7b_fresh")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/qwen7b_followups")
    parser.add_argument("--llm-response", type=Path)
    parser.add_argument("--llm-model")
    parser.add_argument("--attempt", type=int, choices=(1,2), default=1)
    parser.add_argument("--fresh-seed", type=int, default=20261202)
    parser.add_argument("--max-gpu-minutes", type=float, default=0)
    args = parser.parse_args()
    budget = RunBudget(args.max_gpu_minutes)
    # Fail before constructing a workspace if the original run is incomplete.
    cfg = load_json(args.base_dir / "run-config.json")
    load_json(args.base_dir / "test_completed.json")
    base_args = argparse.Namespace(output_dir=args.base_dir, model_dir=Path(cfg["model_path"]),
                                   chunk_tokens=cfg["chunk_tokens"], train_documents=cfg["counts"]["train"],
                                   sdpa_backend=cfg["sdpa_backend"], logits_precision=cfg["logits_precision"])
    uuid = None
    if args.stage != "prepare":
        uuid = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
        if not uuid.startswith("GPU-") or "\n" in uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
            parser.error("Launch GPU stages via bash scripts/run_gpu0.sh python -u scripts/run_qwen7b_followups.py ...")
    import torch
    import transformers
    from importlib.metadata import version
    if transformers.__version__ != "4.57.1":
        raise RuntimeError("Use the pinned requirements-server.txt environment.")
    if uuid and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise RuntimeError("Exactly one visible GPU (physical GPU 0) is required.")
    with precision_context("stable"), attention_context(base_args.sdpa_backend):
        runtime = None
        if uuid:
            runtime = {"gpu_uuid":uuid,"numerical_settings":numerical_settings(),
                       "driver":subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
                       "packages":{n:version(n) for n in ("torch","transformers","huggingface-hub","tokenizers","pyarrow")}}
        base = ServerWorkspace(base_args, runtime)
        follow = Followups(base, args.output_dir, runtime, args.fresh_seed)
        follow.prepare()
        if args.stage == "prepare":
            print("Ready. No GPU model loaded, no follow-up scores computed, and no fresh articles read.")
            return
        # For all, lock the externally generated C proposal before running anything.
        if args.stage == "all":
            follow.proposal(args.llm_response, args.llm_model, args.attempt)
        try:
            if args.stage in ("c-validate", "all"):
                follow.c_validate(budget, args.llm_response, args.llm_model, args.attempt)
            if args.stage in ("run09", "ablations", "all"):
                follow.run_ablation("run09", budget)
            if args.stage in ("run10", "ablations", "all"):
                follow.run_ablation("run10", budget)
            if args.stage in ("c-test", "all"):
                follow.c_test(budget)
        except PauseRun as error:
            print(f"Paused: {error} Resume with the same command.")
            raise SystemExit(75)


if __name__ == "__main__":
    main()
