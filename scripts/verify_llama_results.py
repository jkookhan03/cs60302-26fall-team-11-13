"""Recompute published Llama results with Python's standard library, without a GPU."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = (
    "allocation.py",
    "pipeline.py",
    "layer_profile.py",
    "qwen_eval.py",
    "records.py",
    "report.py",
    "transfers.py",
    "windows.py",
    "model_config.py",
    "server_cli.py",
    "followup.py",
)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def equal(actual, expected, label):
    require(actual == expected, label)


def close(actual, expected, label):
    require(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12), label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def policy_key(policy):
    symbols = {4: "4", 8: "8", 16: "f"}
    return "__".join(axis + "_" + "".join(symbols[b] for b in policy[axis]) for axis in ("w", "kv"))


def bootstrap(values):
    rng = random.Random(42)
    samples = sorted(math.fsum(rng.choices(values, k=len(values))) / len(values) for _ in range(5000))

    def percentile(p):
        position = p * (len(samples) - 1)
        lower, upper = math.floor(position), math.ceil(position)
        fraction = position - lower
        return samples[lower] * (1 - fraction) + samples[upper] * fraction

    return dict(estimate=math.fsum(values) / len(values), low=percentile(0.025), high=percentile(0.975))


def check_archive(archive, check_source):
    inventory = read(archive / "files.json")
    equal(inventory["archive_version"], 1, "Unsupported archive version")
    equal(inventory["model_id"], "meta-llama/Llama-3.2-1B", "Archive model differs")
    entries = inventory["files"]
    declared = [entry["path"] for entry in entries]
    require(len(declared) == len(set(declared)) == 39, "Archive must list 39 distinct files")
    present = {str(p.relative_to(archive)) for p in archive.rglob("*") if p.is_file()}
    equal(present, set(declared) | {"files.json"}, "Archive has missing or extra files")
    for entry in entries:
        path = archive / entry["path"]
        require(archive in path.resolve().parents, "Invalid archive member path")
        data = path.read_bytes()
        equal(len(data), entry["bytes"], "Size mismatch: " + entry["path"])
        equal(hashlib.sha256(data).hexdigest(), entry["sha256"], "Checksum mismatch: " + entry["path"])
    sources = {entry["path"]: entry["sha256"] for entry in inventory["source_files"]}
    equal(set(sources), {"src/" + name for name in SOURCE_NAMES}, "Source inventory differs")
    matches = all(
        (ROOT / name).is_file() and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
        for name, sha in sources.items()
    )
    if check_source:
        require(matches, "Current source differs from the measured source snapshot")
    equal(
        inventory["protocol_id"], read(archive / "protocol.json")["protocol_id"], "Archive protocol differs"
    )
    return matches


def check_windows(manifest):
    ids, articles, token_windows = {}, set(), set()
    equal(
        manifest["dataset_revision"], "b08601e04326c79dfdd32d625aee71d232d685c3", "Dataset revision differs"
    )
    for split, count in (("train", 8), ("validation", 16), ("test", 32)):
        data = manifest["splits"][split]
        require(
            len(data) == len({w["document_id"] for w in data}) == count, "Split coverage differs: " + split
        )
        ids[split] = [w["id"] for w in data]
        equal(len(set(ids[split])), count, "Duplicate window IDs")
        for window in data:
            article, tokens = window["document_id"], tuple(window["tokens"])
            require(
                article.startswith(split + ":") and article not in articles,
                "Article overlap or split mismatch",
            )
            require(
                len(tokens) == 1024 and all(type(t) is int and 0 <= t < 128256 for t in tokens),
                "Invalid token window",
            )
            require(tokens not in token_windows, "Duplicate token window")
            articles.add(article)
            token_windows.add(tokens)
    return ids, articles


def score_groups(path, window_ids, protocol_id, stage):
    grouped = {}
    for row in rows(path):
        equal((row["protocol_id"], row["measured_by"]), (protocol_id, stage), "Score provenance differs")
        require(row["window_id"] in window_ids and int(row["n_tokens"]) == 768, "Score window differs")
        loss, seconds = float(row["nll_sum"]), float(row["seconds"])
        require(
            math.isfinite(loss) and loss >= 0 and math.isfinite(seconds) and seconds >= 0,
            "Nonfinite/negative score",
        )
        group = grouped.setdefault(row["policy"], {})
        require(row["window_id"] not in group, "Duplicate score")
        group[row["window_id"]] = loss / 768
    require(all(set(group) == set(window_ids) for group in grouped.values()), "Incomplete score coverage")
    return grouped


def layer_effects(path, train_ids, protocol_id):
    profile = rows(path)
    equal(len(profile), 398, "Profile row count differs")
    equal(sum(row["reused"] == "0" for row in profile), 392, "Profile measurement count differs")
    equal(len({row["session"] for row in profile}), 1, "Profile session count differs")
    for row in profile:
        require(
            row["protocol_id"] == protocol_id and int(row["n_tokens"]) == 768, "Profile provenance differs"
        )
        require(math.isfinite(float(row["nll_sum"])), "Nonfinite profile loss")
    index = {(int(r["layer"]), r["condition"], r["window_id"]): float(r["nll_sum"]) / 768 for r in profile}
    equal(len(index), len(profile), "Duplicate profile row")
    effects = {}
    for layer in range(16):
        changes = []
        for window in train_ids:
            base = index[-1, "base", window]
            w, kv, both = (index[layer, condition, window] for condition in ("w8", "kv8", "both8"))
            changes.append((w - base, kv - base, both - w - kv + base))
        effects[layer] = dict(
            zip(
                ("s_w", "s_kv", "interaction"),
                (math.fsum(change[i] for change in changes) / 8 for i in range(3)),
            )
        )
    return effects


def candidates(effects):
    def independent_axis(name):
        high = set(sorted(range(16), key=lambda i: (effects[i][name], -i))[:8])
        return tuple(8 if i in high else 4 for i in range(16))

    independent = {"w": independent_axis("s_w"), "kv": independent_axis("s_kv")}

    def options(bits):
        yield bits
        for demote, promote in itertools.product(range(16), repeat=2):
            if bits[demote] == 8 and bits[promote] == 4:
                changed = list(bits)
                changed[demote], changed[promote] = 4, 8
                yield tuple(changed)

    neighborhood = []
    for w, kv in itertools.product(options(independent["w"]), options(independent["kv"])):
        if (w, kv) == (independent["w"], independent["kv"]):
            continue
        sensitivity = math.fsum(
            [effects[i]["s_w"] for i in range(16) if w[i] == 8]
            + [effects[i]["s_kv"] for i in range(16) if kv[i] == 8]
        )
        joint = math.fsum(
            [sensitivity] + [effects[i]["interaction"] for i in range(16) if w[i] == kv[i] == 8]
        )
        neighborhood.append((w, kv, sensitivity, joint))
    equal(len(neighborhood), 4224, "Neighborhood coverage differs")
    ranked = {
        name: sorted(neighborhood, key=lambda row: (row[column], row[0], row[1]))[:4]
        for name, column in (("sensitivity", 2), ("interaction", 3))
    }
    return {axis: list(bits) for axis, bits in independent.items()}, ranked


def check_scores(report, groups, window_ids, policies, label):
    equal(set(groups), {policy_key(p) for p in policies.values()}, label + " policy coverage differs")
    equal(set(report["scores"]), set(policies), label + " condition coverage differs")
    for name, saved in report["scores"].items():
        equal(saved["policy"], policies[name], label + " policy differs")
        values = groups[policy_key(saved["policy"])]
        mean = math.fsum(values[w] for w in window_ids) / len(window_ids)
        close(mean, saved["nll"], label + " mean " + name)
        close(math.exp(mean), saved["perplexity"], label + " perplexity " + name)
        equal((saved["n_documents"], saved["n_tokens"]), (32, 24576), label + " target count differs")


def check_contrasts(report, groups, policies, windows, definitions):
    equal(set(report["contrasts"]), set(definitions), "Contrast coverage differs")
    result = {}
    for name, weights in definitions.items():
        paired = [
            math.fsum(sign * groups[policy_key(policies[label])][window] for label, sign in weights.items())
            for window in windows
        ]
        result[name] = bootstrap(paired)
        for field, value in result[name].items():
            close(value, report["contrasts"][name][field], "Paired contrast differs: " + name + "/" + field)
    return result


def check_memory(archive, protocol, report):
    identity = protocol["model"]
    h, heads, dim, intermediate = (
        identity[k] for k in ("hidden_size", "kv_heads", "head_dim", "intermediate_size")
    )
    per_layer = 2 * h * h + 2 * h * heads * dim + 3 * h * intermediate
    excluded = 2 * (identity["vocab_size"] * h + (2 * identity["n_layers"] + 1) * h)
    memory = read(archive / "theoretical-memory.json")
    equal(set(memory), set(report["scores"]), "Memory policy coverage differs")
    for label, score in report["scores"].items():
        w, kv = score["policy"]["w"], score["policy"]["kv"]
        expected = dict(
            weight_payload_bytes=sum(per_layer * b // 8 for b in w),
            weight_scale_bytes=sum(0 if b == 16 else per_layer // 128 * 2 for b in w),
            excluded_fp16_bytes=excluded,
            kv_payload_bytes=sum(2 * heads * dim * 1024 * b // 8 for b in kv),
            kv_scale_bytes=sum(0 if b == 16 else 2 * heads * 1024 * 2 for b in kv),
        )
        for field, value in expected.items():
            equal(memory[label][field], value, "Memory estimate differs: " + label + "/" + field)
        equal(memory[label]["total_theoretical_bytes"], sum(expected.values()), "Total memory differs")


def check_exports(directory, report, fresh=False):
    fields = ("nll", "perplexity") if fresh else ("nll_nats_per_token", "nll")
    for row in rows(directory / "summary.csv"):
        saved = report["scores"][row["condition"]]
        close(row[fields[0]], saved["nll"], "Summary NLL differs")
        if fresh:
            close(row[fields[1]], saved["perplexity"], "Summary perplexity differs")
            equal(row["policy_key"], policy_key(saved["policy"]), "Summary policy differs")
    columns = (
        ("estimate", "low", "high")
        if fresh
        else ("estimate_nats_per_token", "ci95_low_nats_per_token", "ci95_high_nats_per_token")
    )
    for row in rows(directory / "contrasts.csv"):
        for column, field in zip(columns, ("estimate", "low", "high")):
            close(row[column], report["contrasts"][row["contrast"]][field], "Contrast CSV differs")
    if not fresh:
        for row in rows(directory / "perplexity-summary.csv"):
            saved = report["scores"][row["condition"]]
            close(row["nll"], saved["nll"], "Perplexity summary NLL differs")
            close(row["perplexity"], saved["perplexity"], "Perplexity summary differs")


def verify(archive, check_source=False):
    archive = archive.resolve()
    matches = check_archive(archive, check_source)
    ab = archive / "run-ab"
    protocol, manifest, core = (
        read(p) for p in (archive / "protocol.json", ab / "manifest.json", ab / "core-policy-lock.json")
    )
    plan, start, complete, report = (
        read(ab / p)
        for p in ("search-plan.json", "test-start-lock.json", "test-completion-record.json", "results.json")
    )
    pid = protocol["protocol_id"]
    require(protocol["pilot"] is False and protocol["chunk_tokens"] == 128, "Scoring protocol differs")
    equal(
        (protocol["bootstrap_resamples"], protocol["bootstrap_seed"]),
        (5000, 42),
        "Bootstrap protocol differs",
    )
    model = read(archive / "model.json")
    equal(model["identity"], protocol["model"], "Model identity differs")
    expected = dict(
        head_dim=64,
        hidden_size=2048,
        intermediate_size=8192,
        model_type="llama",
        num_attention_heads=32,
        num_hidden_layers=16,
        num_key_value_heads=8,
        tie_word_embeddings=True,
        vocab_size=128256,
    )
    equal(model["geometry"], expected, "Model geometry differs")
    equal(protocol["model"]["revision"], "4e20de362430cd3b72f300e6b0f18e50e7166e08", "Model revision differs")
    equal(manifest["model_revision"], protocol["model"]["revision"], "Tokenizer revision differs")
    require(core["prepare_optional_c"] is False, "C must be excluded")
    for record in (core, plan, start, complete, report):
        equal(record["protocol_id"], pid, "Protocol ID differs")
    equal(digest(plan), core["search_plan_id"], "Search-plan lock differs")
    equal(digest(core), start["input_locks"]["B"], "Core selection lock differs")
    equal(digest(start), complete["test_input_id"], "Test completion lock differs")
    equal(report["test_input_id"], complete["test_input_id"], "Test result lock differs")
    equal(
        digest(report["environment"])[:16], complete["cache_signature"], "Test environment signature differs"
    )
    equal(report["environment"], core["environment"], "Validation/test environments differ")
    env = report["environment"]
    equal(
        (env["model"], env["model_revision"]),
        (protocol["model"]["model_id"], manifest["model_revision"]),
        "Scorer model differs",
    )
    equal(
        (
            env["dtype"],
            env["attention_backend"],
            env["prefix_tokens"],
            env["chunk_tokens"],
            env["kv_group_size"],
        ),
        ("torch.float16", "sdpa", 256, 128, 64),
        "Scorer configuration differs",
    )
    equal(env["transformers"], "4.57.1", "Transformers version differs")
    equal(
        read(archive / "environment.json")["packages"]["transformers"], "4.57.1", "Environment record differs"
    )
    if matches:
        source = {name: (ROOT / "src" / name).read_text(encoding="utf-8") for name in SOURCE_NAMES}
        equal(
            digest(
                dict(
                    sources=source,
                    manifest=manifest,
                    prefix_tokens=256,
                    chunk_tokens=128,
                    model_configuration=protocol["model"],
                    pilot=False,
                    profile_ranges={"1": list(range(16))},
                )
            ),
            pid,
            "Source/config/manifest fingerprint differs",
        )
    ids, articles = check_windows(manifest)
    effects = layer_effects(ab / "train-profile.csv", ids["train"], pid)
    for layer, values in effects.items():
        for name, value in values.items():
            close(value, plan["effects"][str(layer)][name], "Layer effect differs")
    for row in rows(ab / "layer-effects.csv"):
        for name in ("s_w", "s_kv", "interaction"):
            close(row[name], effects[int(row["layer"])][name], "Layer-effect CSV differs")
    independent, ranked = candidates(effects)
    equal(core["policies"]["independent"], independent, "Independent policy differs")
    validation = score_groups(
        ab / "validation-document-scores.csv", ids["validation"], pid, "core_validation"
    )
    equal(len(validation), 7, "Validation must cover 7 unique policies (112 windows)")
    means = {k: math.fsum(group[w] for w in ids["validation"]) / 16 for k, group in validation.items()}
    for k, value in core["validation_nll"].items():
        close(value, means[k], "Validation mean differs")
    for method, candidates_ in ranked.items():
        proposed = [dict(w=list(row[0]), kv=list(row[1])) for row in candidates_]
        equal(core["candidates"][method], proposed, "Candidate ranking differs: " + method)
        winner = min(
            [independent, *proposed],
            key=lambda p: (means[policy_key(p)], p != independent, tuple(p["w"]), tuple(p["kv"])),
        )
        equal(core["policies"][method], winner, "Validation winner differs")
    for policy in core["policies"].values():
        require(
            all(len(bits) == 16 and bits.count(4) == bits.count(8) == 8 for bits in policy.values()),
            "Layer bit budget differs",
        )
    for row in rows(ab / "candidate-rankings.csv"):
        candidate = ranked[row["method"]][int(row["rank"]) - 1]
        equal(
            row["policy_key"], policy_key(dict(w=candidate[0], kv=candidate[1])), "Candidate CSV rank differs"
        )
        close(row["sensitivity_score"], candidate[2], "Candidate sensitivity prediction differs")
        close(row["interaction_score"], candidate[3], "Candidate interaction prediction differs")
        close(row["validation_nll"], means[row["policy_key"]], "Candidate validation score differs")
    test = score_groups(ab / "test-document-scores.csv", ids["test"], pid, "test")
    equal(len(test), 6, "Test must cover 6 unique policies (192 windows)")
    check_scores(report, test, ids["test"], start["policies"], "test")
    contrasts = check_contrasts(
        report,
        test,
        start["policies"],
        ids["test"],
        dict(
            interaction_A=dict(independent=1, w_only=-1, kv_only=-1, fp16=1),
            gain_B=dict(sensitivity=1, interaction=-1),
            gain_B_vs_independent=dict(independent=1, interaction=-1),
            gain_sensitivity_vs_independent=dict(independent=1, sensitivity=-1),
        ),
    )
    fresh_dir = archive / "run09"
    fresh, lock, done, result = (
        read(fresh_dir / p)
        for p in ("manifest.json", "fresh-test-lock.json", "test-completion-record.json", "results.json")
    )
    equal(digest(fresh), lock["manifest_id"], "Fresh manifest lock differs")
    equal(
        (lock["original_protocol_id"], lock["core_lock_id"]),
        (pid, digest(core)),
        "Run09 selection provenance differs",
    )
    equal(digest(lock), done["test_input_id"], "Run09 completion differs")
    equal(result["test_input_id"], done["test_input_id"], "Run09 result lock differs")
    equal(result["environment"], env, "Run09 scoring environment differs")
    equal(done["environment"], env, "Run09 completion environment differs")
    equal(digest(env), done["cache_signature"], "Run09 cache signature differs")
    equal((fresh["seed"], fresh["model"]), (20261202, protocol["model"]), "Fresh selection differs")
    excluded = set(articles)
    for path in ("audit/window-index.csv", "followup-09/window_index.csv"):
        for row in rows(ROOT / "docs/assets/final-results" / path):
            excluded.add(row.get("document_id") or row["window_id"].rsplit(":", 1)[0])
    equal(set(fresh["excluded_articles"]), excluded, "Fresh exclusions differ")
    windows = fresh["windows"]
    fresh_ids = [window["id"] for window in windows]
    require(
        len(windows) == len(set(fresh_ids)) == len({w["document_id"] for w in windows}) == 32,
        "Fresh coverage differs",
    )
    require(not {w["document_id"] for w in windows} & excluded, "Fresh articles overlap prior panels")
    require(all(len(w["tokens"]) == 1024 for w in windows), "Fresh token window differs")
    fresh_scores = score_groups(fresh_dir / "test-document-scores.csv", fresh_ids, digest(lock), "run09")
    equal(
        (len(fresh_scores), result["unique_test_policies"], result["test_document_evaluations"]),
        (4, 4, 128),
        "Fresh score count differs",
    )
    equal(
        lock["policies"]["interaction_formula_only"],
        core["candidates"]["interaction"][0],
        "Formula-only policy differs",
    )
    check_scores(result, fresh_scores, fresh_ids, lock["policies"], "fresh")
    fresh_contrasts = check_contrasts(
        result,
        fresh_scores,
        lock["policies"],
        fresh_ids,
        dict(
            formula_minus_validated=dict(interaction_formula_only=1, interaction=-1),
            sensitivity_minus_independent=dict(sensitivity=1, independent=-1),
        ),
    )
    index = rows(fresh_dir / "window-index.csv")
    equal([row["window_id"] for row in index], fresh_ids, "Fresh window order differs")
    for row, window in zip(index, windows):
        equal(
            (row["document_id"], int(row["start"])),
            (window["document_id"], window["start"]),
            "Fresh window index differs",
        )
    cost = read(archive / "allocation-cost.json")
    equal(
        (cost["physical_profile_document_evaluations"], cost["physical_validation"]["measured_documents"]),
        (392, 112),
        "Physical cost count differs",
    )
    for method, count in (("independent", 33), ("sensitivity", 33), ("interaction", 49)):
        equal(
            cost["methods"][method]["nominal_unique_profiling_conditions"],
            count,
            "Nominal cost count differs",
        )
    check_memory(archive, protocol, report)
    check_exports(ab, report)
    check_exports(fresh_dir, result, fresh=True)
    return dict(
        status="pass",
        source_matches=matches,
        archive_files=39,
        c_excluded=True,
        fresh_excluded_articles=len(excluded),
        raw_scores=dict(
            profile_export_rows=398,
            profile_measured_windows=392,
            validation_windows=112,
            test_windows=192,
            run09_windows=128,
        ),
        independent_bootstrap_recalculation=dict(main=contrasts, run09=fresh_contrasts),
        main_nll={name: score["nll"] for name, score in report["scores"].items()},
        fresh_nll={name: score["nll"] for name, score in result["scores"].items()},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "docs/assets/llama32-1b")
    parser.add_argument(
        "--check-source", action="store_true", help="Require this checkout to match the measured source"
    )
    parser.add_argument("--json", action="store_true", help="Print recomputed statistics as JSON")
    args = parser.parse_args(argv)
    try:
        summary = verify(args.archive, args.check_source)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print("Llama archive verification failed: " + str(error), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("Llama archive: verified 39 file checksums, model/data locks and policy selections.")
        print(
            "Recomputed 16 layer effects, 4,224 candidates, NLL/perplexity, six paired intervals and theoretical memory."
        )
        print("Measured windows: profiling 392, validation 112, test 192, Run09 128; C excluded.")
        print(
            "Current source: "
            + (
                "matches measured fingerprint"
                if summary["source_matches"]
                else "differs; numerical audit passed (use --check-source to require a match)"
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
