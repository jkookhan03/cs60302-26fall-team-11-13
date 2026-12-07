"""Colab entry points for validation, optional proposals, and held-out evaluation."""

from datetime import datetime, timezone
import math
import re
from time import monotonic

from .allocation import ALL4, FP16, Policy, best_policy, llm_prompt, paired_ci, parse_llm_candidates, rank_candidates
from .layer_profile import merge_profiles
from .records import MODEL_ID, VRAM_FIELDS, ScoreCache, atomic_write, average_nll, digest, freeze_json, load_json, save_json

SEARCH_PLAN = "search_plan.json"
CORE_LOCK = "policies.json"
OPTIONAL_REPLY = "optional_c_reply.json"
OPTIONAL_LOCK = "optional_c_policy.json"
TEST_LOCK = "test_started.json"
TEST_COMPLETE = "test_completed.json"
REJECTED = "optional_c_rejected.json"


def _policy_list(values):
    return [Policy.from_json(item) for item in values]


def _candidate_means(cache, policies, budget):
    return {policy: average_nll(cache.evaluate(policy, budget)) for policy in dict.fromkeys(policies)}


def _cost(cache, policies):
    keys = [(policy.key, window["id"]) for policy in policies for window in cache.windows]
    owned = [key for key in keys if cache.owners[key] == cache.stage]
    if cache.new_documents:
        print(f"New {cache.split} scores this invocation: {cache.new_documents}; seconds: {cache.new_seconds:.1f}")
    return {
        "conditions": len(policies), "documents_per_condition": len(cache.windows),
        "cache_signature": cache.signature,
        "cost_scope": "scores_in_final_compatible_environment",
        "measured_documents": len(owned), "reused_documents": len(keys) - len(owned),
        "measured_seconds": math.fsum(cache.index[key].seconds for key in owned),
        "comparison_seconds": math.fsum(cache.index[key].seconds for key in keys),
        **{field: max((cache.vram[key][field] for key in keys
                       if cache.vram[key][field] is not None), default=None) for field in VRAM_FIELDS},
    }


def _test_not_started(ws):
    if (ws.root / TEST_LOCK).exists():
        raise ValueError("This run has already opened its held-out test. Candidate selection is locked.")


def _fixed_budget(policy):
    high_layers = len(policy.w) // 2
    if any(bits.count(4) != high_layers or bits.count(8) != high_layers
           for bits in (policy.w, policy.kv)):
        raise ValueError(
            f"Each B/C policy must have {high_layers} INT4 and {high_layers} INT8 layers on each axis."
        )
    return policy


def _verified_neighborhood(incumbent, found):
    policies = [_fixed_budget(policy) for policy in _policy_list(found)]
    if len(policies) != 4 or len(set(policies)) != 4 or incumbent in policies:
        raise ValueError("Every search must have four distinct alternatives to the independent policy.")
    for policy in policies:
        if any(sum(left != right for left, right in zip(original, chosen)) not in (0, 2)
               for original, chosen in ((incumbent.w, policy.w), (incumbent.kv, policy.kv))):
            raise ValueError("A locked candidate is outside the single-swap search space.")
    return policies


def _check_winners(lock, incumbent, labels):
    groups = {label: _verified_neighborhood(incumbent, lock["candidates"][label]) for label in labels}
    union = {incumbent}.union(*(set(group) for group in groups.values()))
    raw = lock["validation_nll"]
    if set(raw) != {policy.key for policy in union}:
        raise ValueError("The validation scores do not match the locked candidate sets.")
    means = {policy: float(raw[policy.key]) for policy in union}
    if any(not math.isfinite(nll) or nll < 0 for nll in means.values()):
        raise ValueError("Invalid validation NLL in the handoff.")
    winners = {label: _fixed_budget(Policy.from_json(lock["policies"][label])) for label in labels}
    if any(winners[label] != best_policy(incumbent, groups[label], means) for label in labels):
        raise ValueError("The handoff winners do not match the frozen validation rule.")
    return winners


def load_core(ws):
    locked = ws.load_plan_file(CORE_LOCK)
    if type(locked.get("prepare_optional_c")) is not bool:
        raise ValueError("The core handoff must have an explicit optional C decision.")
    independent = _fixed_budget(Policy.from_json(locked["policies"]["independent"]))
    policies = {"independent": independent, **_check_winners(locked, independent, ("sensitivity", "interaction"))}
    return locked, policies


def load_optional(ws, core, independent):
    locked = ws.load_plan_file(OPTIONAL_LOCK)
    if locked.get("core_lock_id") != digest(core):
        raise ValueError("The optional C handoff comes from a different B run.")
    if locked["status"] == "skipped":
        return locked, {}
    if locked["status"] != "completed":
        raise ValueError("The optional C handoff has an unknown status.")
    if locked["candidates"]["formula_c"] != core["candidates"]["interaction"]:
        raise ValueError("C must compare against the exact interaction candidates from B.")
    return locked, _check_winners(locked, independent, ("formula_c", "llm_c"))


def run_search(ws, budget, prepare_optional_c=False):
    if type(prepare_optional_c) is not bool:
        raise ValueError("PREPARE_OPTIONAL_C must be True or False.")
    locked_path = ws.root / CORE_LOCK
    if locked_path.exists():
        locked, _ = load_core(ws)
        if locked["prepare_optional_c"] != prepare_optional_c:
            raise ValueError("The C decision is locked for this B run. Use the recorded setting.")
        print(f"Core policies already locked: {locked_path}")
        return locked
    _test_not_started(ws)
    effects, profile_cost = merge_profiles(ws)
    rank_started = monotonic()
    independent, sensitivity, interaction = rank_candidates(effects)
    timing_path = ws.root / "allocation_search_timing.json"
    if not timing_path.exists():
        save_json(timing_path, {"candidate_ranking_wall_seconds": monotonic() - rank_started,
                  "non_incumbent_candidates": ((ws.n_layers // 2) ** 2 + 1) ** 2 - 1,
                  "scope": "CPU surrogate ranking only; GPU profiling and validation reported separately"})
    plan = {
        "protocol_id": ws.protocol_id, "independent": independent.to_json(),
        "prepare_optional_c": prepare_optional_c,
        "sensitivity_candidates": [policy.to_json() for policy in sensitivity],
        "interaction_candidates": [policy.to_json() for policy in interaction],
        "profile_cost": profile_cost,
        "effects": {str(layer): values for layer, values in effects.items()},
    }
    freeze_json(ws.root / SEARCH_PLAN, plan)
    prompt_path = ws.root / "optional_c_prompt.txt"
    model_id = getattr(getattr(ws, "model_spec", None), "model_id", MODEL_ID)
    if model_id == MODEL_ID:
        prompt = llm_prompt(effects, independent)
    else:
        prompt = llm_prompt(effects, independent, model_id)
    if prompt_path.exists() and prompt_path.read_text(encoding="utf-8") != prompt:
        raise ValueError("optional_c_prompt.txt differs from the frozen search plan.")
    if not prompt_path.exists():
        atomic_write(prompt_path, lambda f: f.write(prompt))
    if prepare_optional_c:
        print(f"Optional C prompt (train summaries only): {prompt_path}", flush=True)

    ws.check_gpu(budget)
    validation = ScoreCache(ws, "validation", "core_validation")
    means = _candidate_means(validation, [independent, *sensitivity, *interaction], budget)
    policies = {
        "independent": independent,
        "sensitivity": best_policy(independent, sensitivity, means),
        "interaction": best_policy(independent, interaction, means),
    }
    locked = {
        "protocol_id": ws.protocol_id, "search_plan_id": digest(plan),
        "prepare_optional_c": prepare_optional_c,
        "policies": {name: policy.to_json() for name, policy in policies.items()},
        "candidates": {"sensitivity": plan["sensitivity_candidates"], "interaction": plan["interaction_candidates"]},
        "validation_nll": {policy.key: nll for policy, nll in means.items()},
        "environment": validation.environment, "validation_cost": _cost(validation, means),
        "profile_cost": {
            **profile_cost,
            "sensitivity_nominal_conditions": 1 + 2 * ws.n_layers,
            "interaction_nominal_conditions": 1 + 3 * ws.n_layers,
        },
        "proposal_overlap": len(set(sensitivity) & set(interaction)),
    }
    freeze_json(locked_path, locked)
    print(f"Saved policies to {locked_path}.", flush=True)
    return locked


def _record_c_proposal(ws, model, response, attempt, core_lock_id, independent, prompt):
    model, response = model.strip(), response.strip()
    reply_path = ws.root / OPTIONAL_REPLY
    rejected_path = ws.root / REJECTED
    if reply_path.exists():
        locked = ws.load_plan_file(OPTIONAL_REPLY)
        if (model, response, attempt, core_lock_id, prompt) != (
            locked["llm_model"], locked["raw_response"], locked["attempt"], locked["core_lock_id"], locked["prompt"],
        ):
            raise ValueError("A valid C reply is locked. Resume with the same model, attempt and response.")
        return _policy_list(locked["candidates"])

    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("LLM_ATTEMPT must be 1 for the first reply or 2 for the single correction.")
    rejected = load_json(rejected_path) if rejected_path.exists() else []
    if any((item["protocol_id"], item["core_lock_id"], item["llm_model"]) !=
           (ws.protocol_id, core_lock_id, model) for item in rejected):
        raise ValueError("Use the same B run and LLM model when correcting a proposal.")
    if attempt <= len(rejected):
        raise ValueError("This attempt was already rejected. Use attempt 2 for the single correction or skip C.")
    if attempt != len(rejected) + 1:
        raise ValueError("Record the first LLM response before attempting a correction.")
    record = {
        "protocol_id": ws.protocol_id, "core_lock_id": core_lock_id, "llm_model": model,
        "raw_response": response, "attempt": attempt,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "prompt": prompt,
    }
    try:
        proposals = parse_llm_candidates(response, independent)
    except ValueError as error:
        rejected.append({**record, "error": str(error)})
        save_json(rejected_path, rejected)
        remaining = " For one constraint-only correction, set LLM_ATTEMPT=2." if attempt == 1 else " Set SKIP_C=True to finish."
        raise ValueError(f"Optional C proposal rejected: {error}.{remaining}") from error

    freeze_json(reply_path, {**record, "candidates": [policy.to_json() for policy in proposals]})
    return proposals


def run_optional(ws, budget, llm_model, response, attempt=1, skip=False):
    core, policies = load_core(ws)
    if not core["prepare_optional_c"]:
        raise ValueError("Notebook 05 locked A+B only for this run.")
    independent = policies["independent"]
    if (ws.root / OPTIONAL_LOCK).exists():
        locked, _ = load_optional(ws, core, independent)
        print("Optional C outcome is already locked.")
        return locked
    _test_not_started(ws)
    core_id = digest(core)
    if skip:
        rejected = ws.root / REJECTED
        attempted = ws.root / OPTIONAL_REPLY
        attempts = (load_json(attempted)["attempt"] if attempted.exists() else
                    len(load_json(rejected)) if rejected.exists() else 0)
        locked = {"protocol_id": ws.protocol_id, "core_lock_id": core_id,
                  "status": "skipped", "llm_attempts": attempts}
        freeze_json(ws.root / OPTIONAL_LOCK, locked)
        return locked
    if not llm_model.strip() or not response.strip():
        print("Fill LLM_MODEL and LLM_RESPONSE in notebook 06 using optional_c_prompt.txt, then rerun.")
        print(f"Prompt path: {ws.root / 'optional_c_prompt.txt'}")
        return None

    plan = ws.load_plan_file(SEARCH_PLAN)
    if digest(plan) != core["search_plan_id"]:
        raise ValueError("The optional prompt and frozen B policies come from different runs.")
    formula = _policy_list(core["candidates"]["interaction"])
    model_id = ws.model_spec.model_id
    prompt = llm_prompt({int(layer): values for layer, values in plan["effects"].items()}, independent,
                        "Qwen2.5-1.5B" if model_id == MODEL_ID else model_id)
    if (ws.root / "optional_c_prompt.txt").read_text(encoding="utf-8") != prompt:
        raise ValueError("Use the exact optional C prompt generated by notebook 05.")
    proposals = _record_c_proposal(ws, llm_model, response, attempt, core_id, independent, prompt)
    ws.check_gpu(budget)
    validation = ScoreCache(ws, "validation", "optional_validation")
    means = _candidate_means(validation, [independent, *formula, *proposals], budget)
    locked = {
        "protocol_id": ws.protocol_id, "core_lock_id": core_id, "status": "completed",
        "policies": {
            "formula_c": best_policy(independent, formula, means).to_json(),
            "llm_c": best_policy(independent, proposals, means).to_json(),
        },
        "candidates": {
            "formula_c": core["candidates"]["interaction"],
            "llm_c": [policy.to_json() for policy in proposals],
        },
        "validation_nll": {policy.key: score for policy, score in means.items()},
        "llm_model": llm_model.strip(), "llm_attempts": attempt,
        "proposal_overlap": len(set(formula) & set(proposals)),
        "environment": validation.environment, "validation_cost": _cost(validation, means),
    }
    freeze_json(ws.root / OPTIONAL_LOCK, locked)
    print(f"Locked optional C policies: {ws.root / OPTIONAL_LOCK}", flush=True)
    return locked


def _test_policies(ws, mode):
    fp16 = getattr(ws, "fp16", FP16)
    all4 = getattr(ws, "all4", ALL4)
    if mode == "uniform_A_only":
        return {
            "fp16": fp16, "w4_only": Policy(all4.w, fp16.kv),
            "kv4_only": Policy(fp16.w, all4.kv), "all4": all4,
        }, {}
    if mode != "A+B":
        raise ValueError("MODE must be 'A+B' or 'uniform_A_only'.")
    locked, core = load_core(ws)
    independent = core["independent"]
    policies = {"fp16": fp16, "w_only": Policy(independent.w, fp16.kv),
                "kv_only": Policy(fp16.w, independent.kv), **core}
    metadata = {"B": locked}
    if locked["prepare_optional_c"]:
        c, optional = load_optional(ws, locked, independent)
        metadata["C"] = c
        policies.update(optional)
    return policies, metadata


def _contrast(documents, weights, same_policy=False):
    items = list(documents[next(iter(weights))])
    if same_policy:
        return {"estimate": 0.0, "low": 0.0, "high": 0.0, "same_policy": True}
    paired = [math.fsum(sign * documents[label][item].nll for label, sign in weights.items()) for item in items]
    low, high = paired_ci(paired)
    return {"estimate": math.fsum(paired) / len(paired), "low": low, "high": high, "same_policy": False}


def _test_contrasts(policies, documents, mode):
    if mode == "uniform_A_only":
        return {"interaction_A": _contrast(documents, {"all4": 1, "w4_only": -1, "kv4_only": -1, "fp16": 1})}

    def gain(reference, proposed):
        return _contrast(documents, {reference: 1, proposed: -1}, policies[reference] == policies[proposed])

    results = {
        "interaction_A": _contrast(documents, {"independent": 1, "w_only": -1, "kv_only": -1, "fp16": 1}),
        "gain_B": gain("sensitivity", "interaction"),
        "gain_B_vs_independent": gain("independent", "interaction"),
        "gain_sensitivity_vs_independent": gain("independent", "sensitivity"),
    }
    if "llm_c" in policies:
        results["gain_C"] = gain("formula_c", "llm_c")
    return results


def _search_details(policies, metadata, test, unique):
    details = {}
    if not metadata:
        return details
    base = policies["independent"]
    b = metadata["B"]
    details["B"] = {"validation": b["validation_cost"], "profiles": b["profile_cost"],
                    "proposal_overlap": b["proposal_overlap"], "validation_environment": b["environment"]}
    if "C" not in metadata:
        return details
    c = metadata["C"]
    details["C"] = {"status": c["status"], "llm_attempts": c["llm_attempts"]}
    if c["status"] == "completed":
        core_policies = {policy for label, policy in policies.items() if label not in {"llm_c", "formula_c"}}
        extra = set(unique) - core_policies
        sample = Policy.from_json(c["candidates"]["llm_c"][0])
        details["C"].update({
            "validation": c["validation_cost"], "validation_environment": c["environment"],
            "proposal_overlap": c["proposal_overlap"], "llm_model": c["llm_model"],
            "llm_attempts": c["llm_attempts"], "formula_matches_b": policies["formula_c"] == policies["interaction"],
            "llm_selected_independent": policies["llm_c"] == base,
            "example_proposed_swap": {
                axis: [next((i for i, bit in enumerate(original) if bit == 8 and selected[i] == 4), None),
                       next((i for i, bit in enumerate(original) if bit == 4 and selected[i] == 8), None)]
                for axis, original, selected in (("w", base.w, sample.w), ("kv", base.kv, sample.kv))
            },
            "additional_test_documents": len(extra) * len(test.windows),
            "additional_test_seconds": math.fsum(score.seconds for policy in extra for score in unique[policy].values()),
        })
    return details


def run_test(ws, budget, mode="A+B"):
    policies, metadata = _test_policies(ws, mode)
    inputs = {
        "protocol_id": ws.protocol_id, "mode": mode,
        "input_locks": {name: digest(value) for name, value in metadata.items()},
        "policies": {label: policy.to_json() for label, policy in policies.items()},
    }
    input_id = digest(inputs)
    result_root = ws.root / "results" / ("main" if mode == "A+B" else "uniform_a")
    if (ws.root / TEST_COMPLETE).exists():
        finished = ws.load_plan_file(TEST_COMPLETE)
        if finished.get("test_input_id") != input_id:
            raise ValueError("The result folder is already locked to a different final evaluation.")
        signature = finished.get("cache_signature", "")
        if not re.fullmatch("[0-9a-f]{16}", signature):
            raise ValueError("Invalid final result folder signature.")
        output = result_root / signature
        if (output / "results.json").exists():
            from .report import restore_report

            saved = load_json(output / "results.json")
            if saved.get("test_input_id") != input_id:
                raise ValueError("The completed report does not match this test run.")
            restore_report(output, saved)
            print(f"Final evaluation already complete: {output}")
            return output
    if (ws.root / TEST_LOCK).exists():
        freeze_json(ws.root / TEST_LOCK, inputs)
    ws.check_gpu(budget)
    budget.check()
    # Lock complete inputs before reading the first held-out score.
    freeze_json(ws.root / TEST_LOCK, inputs)
    test = ScoreCache(ws, "test", "test")
    # Evaluate the core conditions first. C then only adds distinct final policies.
    unique = {policy: test.evaluate(policy, budget) for policy in dict.fromkeys(policies.values())}
    documents = {label: unique[policy] for label, policy in policies.items()}
    summary_scores = {}
    for label, policy in policies.items():
        record = {
            "policy": policy.to_json(), "nll": average_nll(documents[label]),
            "perplexity": math.exp(average_nll(documents[label])),
            "n_documents": len(documents[label]),
            "n_tokens": sum(score.n_tokens for score in documents[label].values()),
        }
        source = metadata.get("C" if label in {"formula_c", "llm_c"} else "B", {})
        if label in source.get("policies", {}):
            base = policies["independent"]
            record.update({
                "validation_nll": source["validation_nll"][policy.key],
                "w_changed_layers": [i for i, (a, b) in enumerate(zip(base.w, policy.w)) if a != b],
                "kv_changed_layers": [i for i, (a, b) in enumerate(zip(base.kv, policy.kv)) if a != b],
            })
        summary_scores[label] = record
    summary = {
        "protocol_id": ws.protocol_id, "test_input_id": input_id, "mode": mode, "environment": test.environment,
        "scores": summary_scores, "contrasts": _test_contrasts(policies, documents, mode),
        "cost": {"test": _cost(test, unique), **_search_details(policies, metadata, test, unique)},
    }
    from .report import write_report

    output_root = result_root / test.signature[:16]
    write_report(output_root, summary)
    completed = {"protocol_id": ws.protocol_id, "test_input_id": input_id,
                 "cache_signature": test.signature[:16]}
    freeze_json(ws.root / TEST_COMPLETE, completed)
    print(f"Results and figures saved to {output_root}", flush=True)
    return output_root
