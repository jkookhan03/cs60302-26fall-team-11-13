"""Run 09: frozen first-round maps on project-unused training articles."""

from pathlib import Path
import math

from .allocation import Policy, paired_ci
from .pipeline import load_core, load_optional
from .records import ScoreCache, average_nll, digest, freeze_json, load_json, save_csv, save_json
from .windows import DATASET_REVISION, _split_rows, select_windows

FRESH_SEED = 20261202


def archived_article_ids():
    """Use only article identities from Qwen archives, never archived scores/maps."""
    import csv

    root = Path(__file__).resolve().parents[1] / "docs" / "assets" / "final-results"
    articles = set()
    for path in (root / "audit" / "window-index.csv", root / "followup-09" / "window_index.csv"):
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                articles.add(row.get("document_id") or row["window_id"].rsplit(":", 1)[0])
    return articles


def fresh_manifest(ws, excluded):
    from transformers import AutoTokenizer

    spec = ws.model_spec
    tokenizer = AutoTokenizer.from_pretrained(
        spec.source, revision=spec.revision, use_fast=True, local_files_only=spec.local_files_only,
    )
    windows = select_windows(
        _split_rows("train"), "train", lambda t: tokenizer.encode(t, add_special_tokens=False),
        32, 1024, FRESH_SEED, excluded_documents=excluded,
    )
    for item in windows:
        item["id"] = "fresh:" + item["id"]
    return {"model": spec.identity(), "dataset_revision": DATASET_REVISION, "seed": FRESH_SEED,
            "excluded_articles": sorted(excluded), "windows": windows,
            "selection": "existing SHA256 article/offset rule, excluding archived and current articles",
            "reconstruction_limit": "Original Run 09 selection source is absent; seed and eligibility are archived."}


class FreshWorkspace:
    def __init__(self, parent, root, manifest, protocol_id):
        self.parent, self.root, self.manifest, self.protocol_id = parent, root, manifest, protocol_id

    def __getattr__(self, name):
        return getattr(self.parent, name)

    def windows(self, split):
        if split != "test":
            raise ValueError("Run 09 only scores the frozen fresh test panel.")
        return self.manifest["windows"]


def run_fresh(ws, budget):
    if ws.pilot:
        raise ValueError("Run 09 requires a full, locked A/B run.")
    core, chosen = load_core(ws)
    if core["prepare_optional_c"]:
        # Fresh held-out scores must not precede the optional C selection decision.
        load_optional(ws, core, chosen["independent"])
    policies = {**chosen, "interaction_formula_only": Policy.from_json(core["candidates"]["interaction"][0])}
    for policy in policies.values():
        ws.validate_policy(policy)
    excluded = archived_article_ids() | {
        item["document_id"] for split in ws.counts for item in ws.windows(split)
    }
    root = ws.root / "run09"
    path = root / "manifest.json"
    manifest = load_json(path) if path.exists() else fresh_manifest(ws, excluded)
    if (manifest["model"] != ws.model_spec.identity() or manifest["dataset_revision"] != DATASET_REVISION
            or manifest["seed"] != FRESH_SEED or manifest["excluded_articles"] != sorted(excluded)):
        raise ValueError("Run 09 manifest belongs to another model, split, or selection.")
    windows = manifest["windows"]
    if (len(windows) != 32 or len({x["document_id"] for x in windows}) != 32
            or any(x["document_id"] in excluded or not x["document_id"].startswith("train:")
                   or len(x["tokens"]) != 1024 for x in windows)):
        raise ValueError("Fresh articles overlap prior samples or have invalid coverage.")
    freeze_json(path, manifest)
    plan = {"original_protocol_id": ws.protocol_id, "core_lock_id": digest(core),
            "manifest_id": digest(manifest), "policies": {k: p.to_json() for k, p in policies.items()}}
    # Freeze all maps and fresh data before reading any held-out score.
    freeze_json(root / "fresh-test-lock.json", plan)
    fresh = FreshWorkspace(ws, root, manifest, digest(plan))
    completed_path = root / "test-completion-record.json"
    result_path = root / "results.json"
    if completed_path.exists() and result_path.exists():
        completed, saved = load_json(completed_path), load_json(result_path)
        if (completed["test_input_id"] != digest(plan) or saved["test_input_id"] != digest(plan)
                or completed["environment"] != saved["environment"]):
            raise ValueError("Run 09 completion record differs from the frozen evaluation.")
        if all((root / name).exists() for name in ("summary.csv", "contrasts.csv", "experiment_run09.png")):
            return root
    ws.check_gpu(budget)
    cache = ScoreCache(fresh, "test", "run09")
    if completed_path.exists() and load_json(completed_path)["cache_signature"] != cache.signature:
        raise ValueError("Restore Run 09 artifacts using the original scoring environment.")
    unique = {p: cache.evaluate(p, budget) for p in dict.fromkeys(policies.values())}
    documents = {name: unique[p] for name, p in policies.items()}
    scores = {name: {"policy": policies[name].to_json(), "nll": average_nll(docs),
                     "perplexity": math.exp(average_nll(docs)), "n_documents": len(docs),
                     "n_tokens": sum(x.n_tokens for x in docs.values())}
              for name, docs in documents.items()}
    contrasts = {}
    for label, left, right in (
        ("formula_minus_validated", "interaction_formula_only", "interaction"),
        ("sensitivity_minus_independent", "sensitivity", "independent"),
    ):
        values = [documents[left][x["id"]].nll - documents[right][x["id"]].nll for x in windows]
        low, high = paired_ci(values)
        estimate = math.fsum(values) / len(values)
        contrasts[label] = {"estimate": estimate, "low": low, "high": high,
                            "same_policy": policies[left] == policies[right],
                            "left": left, "right": right,
                            "perplexity_change_pct": 100 * math.expm1(estimate),
                            "perplexity_change_low_pct": 100 * math.expm1(low),
                            "perplexity_change_high_pct": 100 * math.expm1(high),
                            "articles_favoring_right": sum(x > 0 for x in values)}
    aliases = {}
    first = {}
    for name, policy in policies.items():
        aliases[name] = first.setdefault(policy.key, name)
    result = {"protocol_id": fresh.protocol_id, "test_input_id": digest(plan), "scores": scores,
              "contrasts": contrasts, "aliases": aliases, "environment": cache.environment,
              "dataset_revision": DATASET_REVISION, "seed": FRESH_SEED,
              "unique_test_policies": len(unique), "test_document_evaluations": len(unique) * 32,
              "new_document_evaluations": cache.new_documents, "new_measured_seconds": cache.new_seconds,
              "selection": manifest["selection"], "reconstruction_limit": manifest["reconstruction_limit"]}
    save_csv(root / "window_index.csv", ("window_id", "document_id", "start"),
             [{"window_id": w["id"], "document_id": w["document_id"], "start": w["start"]} for w in windows])
    save_csv(root / "summary.csv", ("condition", "nll", "perplexity", "policy_key", "alias"),
             [{"condition": name, "nll": score["nll"], "perplexity": score["perplexity"],
               "policy_key": policies[name].key, "alias": aliases[name]} for name, score in scores.items()])
    save_csv(root / "contrasts.csv", ("contrast", "estimate", "low", "high", "same_policy"),
             [{"contrast": k, **{x: v[x] for x in ("estimate", "low", "high", "same_policy")}}
              for k, v in contrasts.items()])
    from .report import _plot
    _plot(root / "experiment_run09.png", "Run 09    Frozen allocations on fresh articles", scores,
          [(name, name.replace("_", " ")) for name in scores], contrasts,
          [(name, name.replace("_", " ")) for name in contrasts])
    save_json(root / "results.json", result)
    freeze_json(root / "test-completion-record.json", {"test_input_id": digest(plan),
                "cache_signature": cache.signature, "environment": cache.environment})
    return root
