"""Locked, resumable Gemma experiments and an audit requiring no model weights."""

from datetime import datetime, timezone
from hashlib import sha256
import math
from pathlib import Path
from time import monotonic, sleep

from .allocation import paired_ci
from .gemma_allocation import (
    GemmaPolicy, best_policy, budget_summary, profile_policy, rank_candidates,
    uniform_policy, validate_budgets,
)
from .records import (
    DocumentScore, RunBudget, average_nll, digest, freeze_json, load_json,
    read_csv, save_csv as _save_csv, save_json,
)
from .windows import DATASET_CONFIGURATION, DATASET_ID, DATASET_REVISION, build_manifest


MODEL_SPECS = {
    "e2b": {"model_id": "google/gemma-4-E2B",
            "model_revision": "433813a669639fd7eaa83155828e9000ed357d53"},
    "e4b": {"model_id": "google/gemma-4-E4B",
            "model_revision": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"},
}
COUNTS = {"train": 8, "validation": 16, "test": 32}
SEQUENCE, PREFIX, CHUNK = 1024, 256, 128
SCORED = SEQUENCE - PREFIX
MIN_FREE_MIB = 1536
INPUT_FORMATS = ("no-bos", "bos")
SOURCE_FILES = (
    "gemma_experiment.py", "gemma_eval.py", "gemma_allocation.py",
    "allocation.py", "records.py", "windows.py", "qwen_eval.py",
)
RUNTIME_FIELDS = ("peak_allocated_mib", "peak_reserved_mib", "free_mib", "total_mib",
                  "current_reserved_mib", "estimated_min_free_mib")
SCORE_FIELDS = ("protocol_id", "policy", "window_id", "nll_sum", "n_tokens", "seconds",
                "stage", *RUNTIME_FIELDS)
CONTRASTS = {
    "interaction_A": {"independent": 1, "w_only": -1, "kv_only": -1, "bf16": 1},
    "sensitivity_minus_independent": {"sensitivity": 1, "independent": -1},
    "interaction_minus_independent": {"interaction": 1, "independent": -1},
    "interaction_minus_sensitivity": {"interaction": 1, "sensitivity": -1},
    "formula_minus_candidates": {"formula_only": 1, "candidates_only": -1},
    "candidates_minus_independent": {"candidates_only": 1, "independent": -1},
    "formula_minus_independent": {"formula_only": 1, "independent": -1},
    "formula_minus_interaction": {"formula_only": 1, "interaction": -1},
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _save_csv_checkpoint(path, fields, rows):
    # Windows scanners can briefly hold a just-written checkpoint open. Retry
    # the complete atomic operation, never replacing it with a non-atomic write.
    for attempt in range(6):
        try:
            _save_csv(path, fields, rows)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * (attempt + 1))


def _runtime_measurements(scorer):
    stats = scorer.runtime_stats()
    stats.setdefault("current_reserved_mib", stats["peak_reserved_mib"])
    stats.setdefault("estimated_min_free_mib", stats["free_mib"])
    _require(all(math.isfinite(float(stats[k])) and float(stats[k]) >= 0
                 for k in RUNTIME_FIELDS), "Invalid runtime memory measurement")
    return {field: stats[field] for field in RUNTIME_FIELDS}


def _source_hashes():
    root = Path(__file__).parent
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def _validate_manifest(manifest, spec):
    expected = {
        **spec, "manifest_version": 1, "dataset_id": DATASET_ID,
        "dataset_configuration": DATASET_CONFIGURATION, "dataset_revision": DATASET_REVISION,
        "sequence_tokens": SEQUENCE, "seed": 42, "document_counts": COUNTS,
    }
    _require(all(manifest.get(k) == v for k, v in expected.items()), "Incompatible Gemma manifest")
    splits = manifest["splits"]
    _require(set(splits) == set(COUNTS), "Unexpected manifest splits")
    seen_ids, seen_documents, seen_tokens = set(), set(), set()
    for split, count in COUNTS.items():
        _require(len(splits[split]) == count, f"Incorrect {split} document count")
        for window in splits[split]:
            document, tokens = window["document_id"], window["tokens"]
            _require(isinstance(document, str) and document.startswith(split + ":")
                     and document not in seen_documents, "Repeated or invalid article")
            _require(isinstance(window["id"], str) and window["id"]
                     and window["id"] not in seen_ids and type(window["start"]) is int
                     and window["start"] >= 0, "Repeated or invalid window")
            _require(len(tokens) == SEQUENCE and all(type(t) is int and t >= 0 for t in tokens)
                     and tuple(tokens) not in seen_tokens, "Invalid or duplicate token window")
            seen_ids.add(window["id"])
            seen_documents.add(document)
            seen_tokens.add(tuple(tokens))


def _format_settings(input_format, bos_token_id, vocab_size):
    _require(input_format in INPUT_FORMATS, "Unsupported input format")
    _require(type(vocab_size) is int and vocab_size > 0, "Invalid model vocabulary size")
    if input_format == "bos":
        _require(type(bos_token_id) is int and 0 <= bos_token_id < vocab_size,
                 "BOS must be an integer token ID inside the loaded model vocabulary")
    else:
        _require(bos_token_id is None, "No-BOS input must not specify a BOS token")
    extra = int(input_format == "bos")
    return {"input_format": input_format, "bos_token_id": bos_token_id, "vocab_size": vocab_size,
            "raw_sequence_tokens": SEQUENCE, "raw_prefix_tokens": PREFIX,
            "sequence_tokens": SEQUENCE + extra, "prefix_tokens": PREFIX + extra,
            "scored_tokens": SCORED}


def _formatted_windows(manifest, settings):
    prefix = [settings["bos_token_id"]] if settings["input_format"] == "bos" else []
    _require(all(token < settings["vocab_size"] for windows in manifest["splits"].values()
                 for window in windows for token in window["tokens"]), "Manifest token exceeds model vocabulary")
    return {split: [{**window, "tokens": [*prefix, *window["tokens"]]} for window in windows]
            for split, windows in manifest["splits"].items()}


def _validate_protocol_format(protocol, manifest):
    if protocol.get("version") == 1:
        _require(protocol.get("sequence_tokens") == SEQUENCE and protocol.get("prefix_tokens") == PREFIX,
                 "Legacy input lengths differ")
        return manifest["splits"]
    _require(protocol.get("version") == 2, "Unsupported experiment protocol version")
    settings = _format_settings(protocol.get("input_format"), protocol.get("bos_token_id"),
                                protocol.get("vocab_size"))
    _require(all(protocol.get(key) == value for key, value in settings.items()), "Input format settings differ")
    windows = _formatted_windows(manifest, settings)
    _require(protocol.get("input_windows_id") == digest(windows), "Formatted input hash mismatch")
    _require(protocol["geometry"].get("budget_sequence_tokens") == settings["sequence_tokens"],
             "KV budget sequence length differs from the input")
    return windows


def profile_jobs(n_w, n_kv, kv_sources):
    """Each W interaction probes its physical source, including shared-cache consumers."""
    yield "base", uniform_policy(n_w, n_kv, 4)
    for i in range(n_w):
        yield f"w:{i}", profile_policy(n_w, n_kv, w_layer=i)
    for j in range(n_kv):
        yield f"kv:{j}", profile_policy(n_w, n_kv, kv_unit=j)
    for i, j in enumerate(kv_sources):
        yield f"joint:{i}", profile_policy(n_w, n_kv, w_layer=i, kv_unit=j)


def _effects(jobs, scores, dimensions):
    means = {name: average_nll(scores[policy.key]) for name, policy in jobs.items()}
    base = means["base"]
    s_w = [means[f"w:{i}"] - base for i in range(len(dimensions["w_costs"]))]
    s_kv = [means[f"kv:{j}"] - base for j in range(len(dimensions["kv_costs"]))]
    interaction = [means[f"joint:{i}"] - means[f"w:{i}"] - means[f"kv:{j}"] + base
                   for i, j in enumerate(dimensions["kv_sources"])]
    return {"s_w": s_w, "s_kv": s_kv, "interaction": interaction}


def _search_plan(protocol_id, effects, dimensions):
    independent, sensitivity, interaction = rank_candidates(**effects, **dimensions)
    _require(len(sensitivity) == len(interaction) == 4, "Need four non-incumbent candidates per method")
    return {
        "protocol_id": protocol_id, "effects": effects,
        "independent": independent.to_json(),
        "sensitivity_candidates": [p.to_json() for p in sensitivity],
        "interaction_candidates": [p.to_json() for p in interaction],
        "budget": budget_summary(independent, dimensions["w_costs"], dimensions["kv_costs"]),
    }


def _selection(protocol_id, plan, validation):
    incumbent = GemmaPolicy.from_json(plan["independent"])
    sensitivity = [GemmaPolicy.from_json(p) for p in plan["sensitivity_candidates"]]
    interaction = [GemmaPolicy.from_json(p) for p in plan["interaction_candidates"]]
    candidates = list(dict.fromkeys([incumbent, *sensitivity, *interaction]))
    means = {p: average_nll(validation[p.key]) for p in candidates}
    full = uniform_policy(len(incumbent.w), len(incumbent.kv), 16)
    policies = {
        "bf16": full, "w_only": GemmaPolicy(incumbent.w, full.kv),
        "kv_only": GemmaPolicy(full.w, incumbent.kv), "independent": incumbent,
        "sensitivity": best_policy(incumbent, sensitivity, means),
        "interaction": best_policy(incumbent, interaction, means),
        "formula_only": interaction[0],
        "candidates_only": min(interaction, key=lambda p: (means[p], p.w, p.kv)),
    }
    return {
        "protocol_id": protocol_id, "search_plan_id": digest(plan),
        "validation_nll": {p.key: means[p] for p in candidates},
        "policies": {name: p.to_json() for name, p in policies.items()},
        "contrasts": CONTRASTS, "selection_split": "validation",
        "bootstrap": {"resamples": 5000, "seed": 42, "unit": "document"},
    }


class ScoreTable:
    """Atomically checkpoint each document; reject incompatible or duplicate rows."""

    def __init__(self, root, stage, protocol_id, windows, scorer=None, frozen=False):
        self.path = Path(root) / f"{stage}-document-scores.csv"
        self.stage, self.protocol_id = stage, protocol_id
        self.windows, self.scorer, self.frozen = windows, scorer, frozen
        self.rows = read_csv(self.path, SCORE_FIELDS) if self.path.exists() else []
        self.groups = {}
        allowed = {w["id"] for w in windows}
        for row in self.rows:
            _require(row["protocol_id"] == protocol_id and row["stage"] == stage
                     and row["window_id"] in allowed, f"Incompatible row in {self.path.name}")
            group = self.groups.setdefault(row["policy"], {})
            _require(row["window_id"] not in group, f"Duplicate row in {self.path.name}")
            group[row["window_id"]] = DocumentScore(float(row["nll_sum"]), int(row["n_tokens"]),
                                                   float(row["seconds"]))
            for field in RUNTIME_FIELDS:
                value = float(row[field])
                _require(math.isfinite(value) and value >= 0, "Invalid runtime measurement")

    def evaluate(self, policy, budget):
        group = self.groups.setdefault(policy.key, {})
        missing = [w for w in self.windows if w["id"] not in group]
        if missing:
            _require(not self.frozen and self.scorer is not None,
                     f"Frozen {self.stage} inputs are missing scores; use a fresh run directory")
            budget.check()
            start = monotonic()
            self.scorer.apply_policy(policy.w, policy.kv)
            switching = monotonic() - start
            print(f"{self.stage}: {len(missing)} documents for {policy.key}", flush=True)
            for window in missing:
                budget.check()
                started = monotonic()
                nll_sum, n_tokens = self.scorer.score(window["tokens"])
                score = DocumentScore(float(nll_sum), int(n_tokens), monotonic() - started + switching)
                switching = 0.0
                stats = _runtime_measurements(self.scorer)
                row = {
                    "protocol_id": self.protocol_id, "policy": policy.key,
                    "window_id": window["id"], "nll_sum": score.nll_sum,
                    "n_tokens": score.n_tokens, "seconds": score.seconds, "stage": self.stage,
                    **stats,
                }
                _save_csv_checkpoint(self.path, SCORE_FIELDS, [*self.rows, row])
                self.rows.append(row)
                group[window["id"]] = score
        return group

    def require_complete(self, policies):
        expected = {p.key for p in policies}
        _require(set(self.groups) == expected, f"Unexpected {self.stage} policy coverage")
        windows = {w["id"] for w in self.windows}
        _require(all(set(self.groups[p]) == windows for p in expected),
                 f"Incomplete {self.stage} documents")


def _results(protocol, selection, test):
    policies = {name: GemmaPolicy.from_json(p) for name, p in selection["policies"].items()}
    ids = protocol["window_order"]["test"]
    scores = {}
    for name, policy in policies.items():
        documents = test[policy.key]
        nll = average_nll(documents)
        scores[name] = {
            "policy": policy.to_json(), "policy_key": policy.key, "nll": nll,
            "perplexity": math.exp(nll), "n_documents": len(documents),
            "n_tokens": sum(s.n_tokens for s in documents.values()),
            "validation_nll": selection["validation_nll"].get(policy.key),
        }
    contrasts = {}
    for name, weights in CONTRASTS.items():
        differences = [math.fsum(weight * test[policies[label].key][window].nll
                                 for label, weight in weights.items()) for window in ids]
        low, high = paired_ci(differences)
        estimate = math.fsum(differences) / len(differences)
        contrasts[name] = {
            "weights": weights, "estimate": estimate, "low": low, "high": high,
            "positive_documents": sum(d > 0 for d in differences),
            "negative_documents": sum(d < 0 for d in differences),
            "same_policy": len(weights) == 2 and len({policies[k] for k in weights}) == 1,
        }
    return {
        "protocol_id": digest(protocol), "selection_id": digest(selection),
        "model": protocol["model"], "environment": protocol["environment"],
        "scores": scores, "contrasts": contrasts,
        "unique_test_policies": len({p.key for p in policies.values()}),
        "test_document_evaluations": len({p.key for p in policies.values()}) * len(ids),
        "scope": "BF16 QDQ, predeclared contrasts on the fixed held-out test split",
        "budget_rule": "floor-half high-bit units within each equal-cost group",
    }


def _export_rows(report):
    summary = [{"condition": name, "nll": s["nll"], "perplexity": s["perplexity"],
                "validation_nll": s["validation_nll"], "n_documents": s["n_documents"],
                "n_tokens": s["n_tokens"], "policy_key": s["policy_key"]}
               for name, s in report["scores"].items()]
    contrasts = [{"contrast": name, **{k: c[k] for k in (
        "estimate", "low", "high", "positive_documents", "negative_documents", "same_policy")}}
                 for name, c in report["contrasts"].items()]
    return {"summary.csv": summary, "contrasts.csv": contrasts}


def _write_exports(root, report):
    for filename, rows in _export_rows(report).items():
        _save_csv_checkpoint(root / filename, tuple(rows[0]), rows)
    save_json(root / "results.json", report)


def _validate_gate(gate, protocol_id):
    _require(gate.get("protocol_id") == protocol_id and gate.get("status") == "passed",
             "Preflight did not pass for this exact configuration; full experiment is blocked")
    measurements = gate.get("measurements", [])
    _require([row.get("condition") for row in measurements]
             == ["bf16", "all4", "mixed", "bf16_restored"], "Incomplete preflight measurements")
    for row in measurements:
        _require(row.get("n_tokens") == SCORED and math.isfinite(row["nll"])
                 and row["nll"] >= 0 and row["estimated_min_free_mib"] >= MIN_FREE_MIB,
                 "Invalid or insufficient preflight measurement")
    _require(math.isclose(measurements[0]["nll"], measurements[-1]["nll"],
                         rel_tol=0, abs_tol=1e-7), "Preflight BF16 restore differs")


class GemmaExperiment:
    def __init__(self, root, model_key, scorer=None, manifest=None, source_fingerprints=None,
                 input_format="no-bos"):
        _require(model_key in MODEL_SPECS, f"Unsupported model key: {model_key}")
        _require(input_format in INPUT_FORMATS, "Unsupported input format")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_key, self.spec = model_key, MODEL_SPECS[model_key]
        manifest_path = self.root / "manifest.json"
        if manifest is None:
            manifest = load_json(manifest_path) if manifest_path.exists() else build_manifest(
                **self.spec, train_documents=8, validation_documents=16, test_documents=32,
                sequence_tokens=SEQUENCE, seed=42,
            )
        _validate_manifest(manifest, self.spec)
        freeze_json(manifest_path, manifest)
        self.manifest = manifest
        extra = int(input_format == "bos")
        if scorer is None:
            from .gemma_eval import GemmaScorer
            scorer = GemmaScorer(**self.spec, prefix_tokens=PREFIX + extra, chunk_tokens=CHUNK,
                                 budget_sequence_tokens=SEQUENCE + extra)
        self.scorer = scorer
        settings = _format_settings(input_format,
            getattr(scorer.config, "bos_token_id", None) if input_format == "bos" else None,
            scorer.config.vocab_size)
        _require(scorer.prefix_tokens == settings["prefix_tokens"] and scorer.chunk_tokens == CHUNK,
                 "Scorer prefix/chunk differs from the input format")
        self.windows = _formatted_windows(manifest, settings)
        dimensions = {"w_costs": list(scorer.w_costs), "kv_costs": list(scorer.kv_costs),
                      "kv_sources": list(scorer.kv_sources)}
        self.protocol = {
            "version": 2, "model": self.spec, "manifest_id": digest(manifest),
            "source_hashes": source_fingerprints if source_fingerprints is not None else _source_hashes(),
            "environment": scorer.environment(), "geometry": scorer.geometry(),
            "dimensions": dimensions, **settings, "input_windows_id": digest(self.windows),
            "chunk_tokens": CHUNK, "dtype": "bfloat16", "seed": 42,
            "window_order": {split: [w["id"] for w in windows]
                             for split, windows in manifest["splits"].items()},
            "contrasts": CONTRASTS, "min_free_mib": MIN_FREE_MIB,
            "selection": "four candidates per surrogate, independent incumbent retained",
        }
        _validate_protocol_format(self.protocol, manifest)
        freeze_json(self.root / "protocol.json", self.protocol)
        self.protocol_id = digest(self.protocol)
        self.dimensions = dimensions

    def preflight(self):
        started = monotonic()
        record = {"protocol_id": self.protocol_id, "started_utc": _utc(), "status": "running",
                  "minimum_free_mib_required": MIN_FREE_MIB, "measurements": []}
        save_json(self.root / "preflight.json", record)
        full = uniform_policy(self.scorer.n_layers, self.scorer.n_kv_units, 16)
        window = self.windows["train"][0]
        try:
            checks = self.scorer.smoke(window["tokens"])
            record["smoke"] = checks
            _require(isinstance(checks, dict) and checks
                     and not any(value is False for value in checks.values()), "Smoke checks did not pass")
            # Zero sensitivities give a deterministic, budget-valid mixed map.
            mixed, _, _ = rank_candidates(
                [0.0] * self.scorer.n_layers, [0.0] * self.scorer.n_kv_units,
                [0.0] * self.scorer.n_layers, **self.dimensions,
            )
            baseline = None
            for label, policy in (("bf16", full),
                                  ("all4", uniform_policy(len(full.w), len(full.kv), 4)),
                                  ("mixed", mixed), ("bf16_restored", full)):
                stage = monotonic()
                self.scorer.apply_policy(policy.w, policy.kv)
                nll_sum, count = self.scorer.score(window["tokens"])
                score = DocumentScore(float(nll_sum), int(count), monotonic() - stage)
                stats = _runtime_measurements(self.scorer)
                measurement = {"condition": label, "nll": score.nll, "n_tokens": score.n_tokens,
                               "seconds": score.seconds, **stats}
                record["measurements"].append(measurement)
                save_json(self.root / "preflight.json", record)
                _require(stats["estimated_min_free_mib"] >= MIN_FREE_MIB,
                         f"{label}: estimated minimum free memory is only "
                         f"{stats['estimated_min_free_mib']:.0f} MiB; require {MIN_FREE_MIB}")
                if label == "bf16":
                    baseline = score.nll
                elif label == "bf16_restored":
                    _require(math.isclose(score.nll, baseline, rel_tol=0, abs_tol=1e-7),
                             "BF16 weights did not restore to the original score")
            record["status"] = "passed"
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            record["elapsed_seconds"] = monotonic() - started
            record["completed_utc"] = _utc()
            save_json(self.root / "preflight.json", record)
        return record

    def run(self, max_minutes=0):
        gate_path = self.root / "preflight.json"
        gate = load_json(gate_path) if gate_path.exists() else self.preflight()
        _validate_gate(gate, self.protocol_id)
        budget = RunBudget(max_minutes)
        jobs = dict(profile_jobs(self.scorer.n_layers, self.scorer.n_kv_units,
                                 self.dimensions["kv_sources"]))
        jobs_record = {"protocol_id": self.protocol_id,
                       "jobs": {name: policy.to_json() for name, policy in jobs.items()}}
        freeze_json(self.root / "profile-plan.json", jobs_record)
        train = ScoreTable(self.root, "train", self.protocol_id, self.windows["train"],
                           self.scorer, frozen=any((self.root / name).exists() for name in (
                               "search-plan.json", "selection-lock.json", "test-start-lock.json", "completion.json")))
        for policy in dict.fromkeys(jobs.values()):
            train.evaluate(policy, budget)
        train.require_complete(jobs.values())
        effects = _effects(jobs, train.groups, self.dimensions)
        plan = _search_plan(self.protocol_id, effects, self.dimensions)
        freeze_json(self.root / "search-plan.json", plan)
        candidates = [GemmaPolicy.from_json(plan["independent"]),
                      *map(GemmaPolicy.from_json, plan["sensitivity_candidates"]),
                      *map(GemmaPolicy.from_json, plan["interaction_candidates"])]
        validation = ScoreTable(self.root, "validation", self.protocol_id,
                                self.windows["validation"], self.scorer,
                                frozen=any((self.root / name).exists() for name in (
                                    "selection-lock.json", "test-start-lock.json", "completion.json")))
        for policy in dict.fromkeys(candidates):
            validate_budgets(policy, self.dimensions["w_costs"], self.dimensions["kv_costs"])
            validation.evaluate(policy, budget)
        validation.require_complete(candidates)
        selection = _selection(self.protocol_id, plan, validation.groups)
        freeze_json(self.root / "selection-lock.json", selection)
        policies = [GemmaPolicy.from_json(p) for p in selection["policies"].values()]
        freeze_json(self.root / "test-start-lock.json", {
            "protocol_id": self.protocol_id, "selection_id": digest(selection),
            "policies": selection["policies"], "contrasts": CONTRASTS,
        })
        test = ScoreTable(self.root, "test", self.protocol_id, self.windows["test"],
                          self.scorer, frozen=(self.root / "completion.json").exists())
        for policy in dict.fromkeys(policies):
            test.evaluate(policy, budget)
        test.require_complete(policies)
        report = _results(self.protocol, selection, test.groups)
        report["selection_document_evaluations"] = {
            "profiling": len(train.rows), "validation": len(validation.rows),
        }
        _write_exports(self.root, report)
        freeze_json(self.root / "completion.json", {
            "protocol_id": self.protocol_id, "selection_id": digest(selection),
            "test_start_id": digest(load_json(self.root / "test-start-lock.json")),
            "results_id": digest(report),
        })
        return audit(self.root)


def audit(root):
    """Recompute selections and every contrast from raw document scores, without a GPU."""
    root = Path(root)
    protocol, manifest = load_json(root / "protocol.json"), load_json(root / "manifest.json")
    _validate_manifest(manifest, protocol["model"])
    _require(digest(manifest) == protocol["manifest_id"], "Manifest hash mismatch")
    protocol_id = digest(protocol)
    _require(protocol["model"] in MODEL_SPECS.values(), "Unregistered model revision")
    windows = _validate_protocol_format(protocol, manifest)
    _require(all(protocol.get(key) == value for key, value in {
        "chunk_tokens": CHUNK, "dtype": "bfloat16", "seed": 42, "min_free_mib": MIN_FREE_MIB,
    }.items()), "Fixed experiment settings differ")
    _validate_gate(load_json(root / "preflight.json"), protocol_id)
    _require(protocol["contrasts"] == CONTRASTS, "Contrast definitions differ")
    _require(protocol["window_order"] == {s: [w["id"] for w in windows]
                                         for s, windows in manifest["splits"].items()},
             "Window pairing order differs")
    dimensions = protocol["dimensions"]
    jobs = dict(profile_jobs(len(dimensions["w_costs"]), len(dimensions["kv_costs"]),
                             dimensions["kv_sources"]))
    _require(load_json(root / "profile-plan.json") == {
        "protocol_id": protocol_id, "jobs": {n: p.to_json() for n, p in jobs.items()}},
        "Profile plan differs")
    train = ScoreTable(root, "train", protocol_id, windows["train"])
    train.require_complete(jobs.values())
    plan = _search_plan(protocol_id, _effects(jobs, train.groups, dimensions), dimensions)
    _require(plan == load_json(root / "search-plan.json"), "Archived profiles do not reproduce search plan")
    candidates = [GemmaPolicy.from_json(plan["independent"]),
                  *map(GemmaPolicy.from_json, plan["sensitivity_candidates"]),
                  *map(GemmaPolicy.from_json, plan["interaction_candidates"])]
    validation = ScoreTable(root, "validation", protocol_id, windows["validation"])
    validation.require_complete(candidates)
    selection = _selection(protocol_id, plan, validation.groups)
    _require(selection == load_json(root / "selection-lock.json"), "Validation selection differs")
    expected_start = {"protocol_id": protocol_id, "selection_id": digest(selection),
                      "policies": selection["policies"], "contrasts": CONTRASTS}
    _require(expected_start == load_json(root / "test-start-lock.json"), "Held-out input lock differs")
    test = ScoreTable(root, "test", protocol_id, windows["test"])
    test.require_complete(map(GemmaPolicy.from_json, selection["policies"].values()))
    report = _results(protocol, selection, test.groups)
    report["selection_document_evaluations"] = {"profiling": len(train.rows), "validation": len(validation.rows)}
    _require(report == load_json(root / "results.json"), "Reported means or paired intervals differ")
    for filename, rows in _export_rows(report).items():
        expected = [{key: "" if value is None else str(value) for key, value in row.items()}
                    for row in rows]
        _require(read_csv(root / filename, tuple(rows[0])) == expected,
                 f"Reported CSV differs: {filename}")
    _require(load_json(root / "completion.json") == {
        "protocol_id": protocol_id, "selection_id": digest(selection),
        "test_start_id": digest(expected_start), "results_id": digest(report)}, "Completion hash mismatch")
    return report
