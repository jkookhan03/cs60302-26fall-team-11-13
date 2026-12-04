"""Check the archived experiments from their exported scores without loading the model."""

import csv
import math
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation import FP16, Policy, best_policy, llm_prompt, paired_ci, parse_llm_candidates, rank_candidates
from src.layer_profile import merge_profiles, profile_filename
from src.records import DocumentScore, PREFIX, SCORED, SCORE_FIELDS, average_nll, digest, load_json, read_csv
from src.report import CONTRAST_FIELDS, SUMMARY_FIELDS
from src.windows import DATASET_REVISION


EXPORTS = ROOT / "docs" / "assets" / "final-results"
AUDIT = EXPORTS / "audit"
CONTRASTS = {
    "interaction_A": {"independent": 1, "w_only": -1, "kv_only": -1, "fp16": 1},
    "gain_B": {"sensitivity": 1, "interaction": -1},
    "gain_B_vs_independent": {"independent": 1, "interaction": -1},
    "gain_sensitivity_vs_independent": {"independent": 1, "sensitivity": -1},
    "gain_C": {"formula_c": 1, "llm_c": -1},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score_groups(split, protocol_id, windows, *, path=None):
    if path is None:
        path = AUDIT / f"{split}-document-scores.csv"
    stage = {"validation": "core_validation", "test": "test"}[split]
    groups = {}
    allowed = set(windows)
    for row in read_csv(path, SCORE_FIELDS):
        window = row["window_id"]
        scores = groups.setdefault(row["policy"], {})
        require(row["protocol_id"] == protocol_id and window in allowed, f"Invalid row in {path.name}")
        require(row["measured_by"] == stage, f"Unexpected scoring stage in {path.name}")
        require(window not in scores, f"Duplicate score in {path.name}")
        scores[window] = DocumentScore(float(row["nll_sum"]), int(row["n_tokens"]), float(row["seconds"]))
    require(groups and all(set(scores) == allowed for scores in groups.values()), f"Incomplete {split} scores")
    return groups


def regenerate_profiles(protocol_id, train_ids):
    fields = ("layer", "s_w", "s_kv", "interaction")
    windows = [{"id": window} for window in train_ids]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for runner in range(1, 5):
            copyfile(AUDIT / f"train-profile-{runner:02d}.csv", root / profile_filename(runner))
        workspace = SimpleNamespace(root=root, protocol_id=protocol_id, windows=lambda split: windows)
        effects, cost = merge_profiles(workspace)
        require(read_csv(root / "profiles.csv", fields) == read_csv(AUDIT / "layer-effects.csv", fields),
                "The runner profiles do not reproduce the layer effects")
    return effects, cost


def check_validation(lock, selected, independent, means):
    covered = {independent.key}
    for label, entries in lock["candidates"].items():
        candidates = [Policy.from_json(entry) for entry in entries]
        losses = {policy: means[policy.key] for policy in [independent, *candidates]}
        covered.update(policy.key for policy in losses)
        require(best_policy(independent, candidates, losses).to_json() == selected[label],
                f"Validation does not reproduce the {label} selection")
    require({key: means[key] for key in covered} == lock["validation_nll"], "Validation means differ")


def check_csv_exports(directory, report):
    protocol = report["protocol_id"]
    summary = read_csv(directory / "summary.csv", SUMMARY_FIELDS)
    contrasts = read_csv(directory / "contrasts.csv", CONTRAST_FIELDS)
    require(len(summary) == len(report["scores"]) and
            {row["condition"] for row in summary} == set(report["scores"]), "Summary condition labels differ")
    for row in summary:
        entry = report["scores"][row["condition"]]
        expected = {
            "protocol_id": protocol, "condition": row["condition"],
            "nll_nats_per_token": str(entry["nll"]),
            "validation_nll_nats_per_token": str(entry.get("validation_nll", "")),
            "n_documents": str(entry["n_documents"]), "n_tokens": str(entry["n_tokens"]),
        }
        for axis in ("w", "kv"):
            expected[f"{axis}_bits"] = " ".join(map(str, entry["policy"][axis]))
            change_key = f"{axis}_changed_layers"
            expected[change_key] = " ".join(map(str, entry.get(change_key, [])))
        require(row == expected, f"Summary CSV differs for {row['condition']}")
    require(len(contrasts) == len(report["contrasts"]) and
            {row["contrast"] for row in contrasts} == set(report["contrasts"]), "Contrast labels differ")
    for row in contrasts:
        entry = report["contrasts"][row["contrast"]]
        expected = {
            "protocol_id": protocol, "contrast": row["contrast"],
            "estimate_nats_per_token": str(entry["estimate"]),
            "ci95_low_nats_per_token": str(entry["low"]),
            "ci95_high_nats_per_token": str(entry["high"]), "same_policy": str(entry["same_policy"]),
        }
        require(row == expected, f"Contrast CSV differs for {row['contrast']}")


def check_run(run, report, effects, profile_cost, validation, test, test_ids):
    path = AUDIT / run
    plan = load_json(path / "search-plan.json")
    core = load_json(path / "core-policy-lock.json")
    start = load_json(path / "test-start-lock.json")
    completion = load_json(path / "test-completion-record.json")
    independent, sensitivity, interaction = rank_candidates(effects)
    expected_plan = {
        "protocol_id": report["protocol_id"], "independent": independent.to_json(),
        "prepare_optional_c": run == "run-abc",
        "sensitivity_candidates": [policy.to_json() for policy in sensitivity],
        "interaction_candidates": [policy.to_json() for policy in interaction],
        "profile_cost": profile_cost, "effects": {str(layer): values for layer, values in effects.items()},
    }
    require(plan == expected_plan and digest(plan) == core["search_plan_id"], f"Search plan differs for {run}")
    require(core["prepare_optional_c"] == plan["prepare_optional_c"] and
            core["policies"]["independent"] == plan["independent"] and
            core["candidates"] == {"sensitivity": plan["sensitivity_candidates"],
                                   "interaction": plan["interaction_candidates"]},
            f"Core lock differs from the candidate plan for {run}")
    check_validation(core, core["policies"], independent, validation)
    expected_policies = {
        "fp16": FP16.to_json(),
        "w_only": Policy(independent.w, FP16.kv).to_json(),
        "kv_only": Policy(FP16.w, independent.kv).to_json(),
        **core["policies"],
    }
    locks = {"B": digest(core)}
    if plan["prepare_optional_c"]:
        reply = load_json(path / "llm-reply-record.json")
        c = load_json(path / "c-policy-lock.json")
        prompt = llm_prompt(effects, independent)
        require(reply["prompt"] == prompt and reply["core_lock_id"] == c["core_lock_id"] == locks["B"],
                "C response and prompt do not belong to the locked B run")
        proposals = parse_llm_candidates(reply["raw_response"], independent)
        require([policy.to_json() for policy in proposals] ==
                reply["candidates"] == c["candidates"]["llm_c"] == c["candidates"]["formula_c"]
                == core["candidates"]["interaction"], "C proposals differ from the formula shortlist")
        require(c["status"] == "completed" and c["llm_attempts"] == reply["attempt"] == 1 and
                c["llm_model"] == reply["llm_model"], "C proposal metadata differs")
        check_validation(c, c["policies"], independent, validation)
        c_cost = report["cost"]["C"]
        require(c_cost["validation"] == c["validation_cost"] and
                c_cost["validation"]["measured_documents"] == 0 and
                c_cost["validation"]["reused_documents"] == 16 * len(c["validation_nll"]) == 80 and
                c_cost["additional_test_documents"] == 0, "C score reuse counts differ")
        require(set(map(Policy.from_json, c["policies"].values())) <=
                set(map(Policy.from_json, expected_policies.values())), "C adds a new final test allocation")
        expected_policies.update(c["policies"])
        locks["C"] = digest(c)

    policies = {label: Policy.from_json(record["policy"]) for label, record in report["scores"].items()}
    require(start == {"protocol_id": report["protocol_id"], "mode": "A+B", "input_locks": locks,
                      "policies": expected_policies} and
            expected_policies == {label: policy.to_json() for label, policy in policies.items()},
            f"Tested policies differ from the frozen selections for {run}")
    require(digest(start) == completion["test_input_id"] == report["test_input_id"] and
            digest(report["environment"])[:16] == completion["cache_signature"],
            f"Completion record differs for {run}")
    require(set(test) == {policy.key for policy in policies.values()}, f"Unexpected test policies for {run}")
    documents = {label: test[policy.key] for label, policy in policies.items()}
    for label, record in report["scores"].items():
        rows = documents[label]
        require((len(rows), sum(score.n_tokens for score in rows.values()), average_nll(rows)) ==
                (record["n_documents"], record["n_tokens"], record["nll"]), f"Test mean differs for {run} {label}")
        if "validation_nll" in record:
            require(validation[policies[label].key] == record["validation_nll"],
                    f"Reported validation mean differs for {run} {label}")
    expected = {name for name in CONTRASTS if name != "gain_C" or plan["prepare_optional_c"]}
    require(set(report["contrasts"]) == expected, f"Unexpected reported contrasts for {run}")
    for name in sorted(expected):
        weights = CONTRASTS[name]
        paired = [math.fsum(weight * documents[label][window].nll for label, weight in weights.items())
                  for window in test_ids]
        same_policy = len(weights) == 2 and len({policies[label] for label in weights}) == 1
        low, high = paired_ci(paired)
        require({"estimate": math.fsum(paired) / len(paired), "low": low, "high": high,
                 "same_policy": same_policy} == report["contrasts"][name], f"Contrast differs for {run} {name}")
    print(f"{run}: verified {len(policies)} test conditions and {len(expected)} paired contrasts.")


def check_fresh_contrasts(path, report, documents, windows):
    pairs = {
        "surrogate_minus_hybrid_round1": ("interaction_surrogate_only", "interaction_round1"),
        "sensitivity_minus_independent": ("sensitivity_round1", "independent"),
    }
    rows = read_csv(path / "contrasts.csv", (
        "contrast", "left", "right", "estimate", "low", "high", "perplexity_change_pct",
        "perplexity_change_low_pct", "perplexity_change_high_pct", "same_policy",
    ))
    csv_by_name = {row["contrast"]: row for row in rows}
    require(len(rows) == 2 and set(csv_by_name) == set(pairs) == set(report["contrasts"]),
            "Unexpected run 09 contrasts")
    wins = {}
    for name, (left, right) in pairs.items():
        differences = [documents[left][window].nll - documents[right][window].nll for window in windows]
        bounds = (math.fsum(differences) / len(differences), *paired_ci(differences))
        saved = report["contrasts"][name]
        require((saved["left"], saved["right"]) == (left, right) and saved["same_policy"] is False and
                tuple(saved[key] for key in ("estimate", "low", "high")) == bounds,
                f"Run 09 contrast or interval differs for {name}")
        for delta, key in zip(bounds, ("perplexity_change_pct", "perplexity_change_low_pct",
                                       "perplexity_change_high_pct")):
            require(math.isclose(100 * math.expm1(delta), saved[key], rel_tol=1e-12, abs_tol=1e-12),
                    f"Run 09 perplexity change differs for {name}")
        require(csv_by_name[name] == {"contrast": name, **{key: str(value) for key, value in saved.items()}},
                f"Run 09 contrast CSV differs for {name}")
        wins[name] = sum(value > 0 for value in differences)
    return wins


def check_fresh_run(original_splits):
    path = EXPORTS / "followup-09"
    report = load_json(path / "results.json")
    lock = load_json(path / "fresh-test-lock.json")
    complete = load_json(path / "test-completion-record.json")
    core = load_json(AUDIT / "run-ab" / "core-policy-lock.json")
    settings = lock["settings"]
    require(digest(lock) == complete["test_input_id"] == report["test_input_id"] and
            digest(report["environment"])[:16] == complete["cache_signature"] and
            report["environment"] == complete["environment"], "Run 09 completion record differs")
    require(settings["original_core_id"] == digest(core) and lock["original_protocol_id"] == core["protocol_id"]
            and settings["second_round"] is False and lock["round_two_id"] is None
            and report["round_two"] is None and report["seed"] == settings["fresh_seed"],
            "Run 09 settings differ from the planned follow-up")
    require(report["dataset_revision"] == DATASET_REVISION and report["environment"] == core["environment"]
            and report["prefix_tokens"] == report["environment"]["prefix_tokens"] == PREFIX,
            "Run 09 dataset or scorer metadata differs")

    policies = {
        "independent": core["policies"]["independent"],
        "sensitivity_round1": core["policies"]["sensitivity"],
        "interaction_round1": core["policies"]["interaction"],
        "interaction_surrogate_only": core["candidates"]["interaction"][0],
    }
    require(lock["policies"] == policies == {name: score["policy"] for name, score in report["scores"].items()}
            and policies["interaction_round1"] == policies["independent"], "Run 09 used different maps")

    index = read_csv(path / "window_index.csv", ("window_id", "document_id", "start"))
    windows = [row["window_id"] for row in index]
    articles = {row["document_id"] for row in index}
    previous_articles = {window.rsplit(":", 1)[0] for split in original_splits.values() for window in split}
    require(len(windows) == len(set(windows)) == len(articles) == 32 == report["n_documents"]
            == settings["fresh_documents"] and not articles & previous_articles
            and report["source_split"] == "train" and report["tokens_per_document"] == SCORED
            and all(row["document_id"].startswith("train:") and int(row["start"]) >= 0
                    and row["window_id"] == f"fresh:{row['document_id']}:{int(row['start']):06d}"
                    for row in index), "Run 09 article index differs or overlaps an original split")

    test = score_groups("test", report["test_input_id"], windows, path=path / "test_document_scores.csv")
    keys = {name: Policy.from_json(bits).key for name, bits in policies.items()}
    require(report["original_surrogate_only_validation_nll"] ==
            core["validation_nll"][keys["interaction_surrogate_only"]],
            "Run 09 formula-only validation NLL differs from the original lock")
    require(set(test) == set(keys.values()) and len(test) == report["unique_test_policies"] == 3
            and report["test_document_evaluations"] == 96, "Run 09 score coverage differs")
    documents = {name: test[key] for name, key in keys.items()}
    summary = read_csv(path / "summary.csv", ("condition", "nll_nats_per_token", "perplexity",
                                             "n_documents", "n_tokens", "policy_key"))
    require(len(summary) == len(policies) and {row["condition"] for row in summary} == set(policies),
            "Unexpected run 09 summary conditions")
    for row in summary:
        name = row["condition"]
        scores, saved = documents[name], report["scores"][name]
        nll = average_nll(scores)
        require(nll == saved["nll"] == float(row["nll_nats_per_token"])
                and math.isclose(math.exp(nll), saved["perplexity"], rel_tol=1e-12)
                and float(row["perplexity"]) == saved["perplexity"]
                and len(scores) == saved["n_documents"] == int(row["n_documents"]) == 32
                and saved["n_tokens"] == int(row["n_tokens"]) == 32 * SCORED
                and row["policy_key"] == keys[name], f"Run 09 summary differs for {name}")

    require(report["primary_contrast"] == "surrogate_minus_hybrid_round1" and
            lock["contrasts"] == {label: {"left": row["left"], "right": row["right"]}
                                  for label, row in report["contrasts"].items()},
            "Run 09 contrast definitions differ")
    wins = check_fresh_contrasts(path, report, documents, windows)
    primary = wins[report["primary_contrast"]]
    print(f"run-09: verified 96 document scores and two paired contrasts; {primary}/32 favor the validated map.")


def main():
    with (AUDIT / "window-index.csv").open(encoding="utf-8", newline="") as handle:
        ordered = list(csv.DictReader(handle))
    splits = {split: [row["window_id"] for row in ordered if row["split"] == split]
              for split in ("train", "validation", "test")}
    require([len(ids) for ids in splits.values()] == [8, 16, 32] and
            len({row["window_id"] for row in ordered}) == len(ordered) == 56, "Unexpected window index")
    followup = load_json(EXPORTS / "results.json")
    original = load_json(AUDIT / "run-ab" / "results.json")
    protocol = followup["protocol_id"]
    require(original["protocol_id"] == protocol, "Run protocols differ")
    effects, profile_cost = regenerate_profiles(protocol, splits["train"])
    validation = {key: average_nll(scores) for key, scores in
                  score_groups("validation", protocol, splits["validation"]).items()}
    test = score_groups("test", protocol, splits["test"])
    require(len(validation) == 9 and len(test) == 5, "Unexpected number of unique allocations")
    for run, report in (("run-ab", original), ("run-abc", followup)):
        check_run(run, report, effects, profile_cost, validation, test, splits["test"])
        check_csv_exports(AUDIT / run if run == "run-ab" else EXPORTS, report)
    check_fresh_run(splits)
    print("All reported NLL means and paired intervals reproduce from the archived scores.")


if __name__ == "__main__":
    main()
