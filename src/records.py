"""Shared settings, manifests, and resumable per-document score storage."""

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
from time import monotonic

from .model_config import QWEN
from .allocation import Policy
from .windows import DATASET_CONFIGURATION, DATASET_ID, DATASET_REVISION, build_manifest

MODEL_ID = QWEN.model_id
MODEL_REVISION = QWEN.revision
SEQUENCE = 1024
PREFIX = 256
SCORED = SEQUENCE - PREFIX
COUNTS = {"validation": 16, "test": 32}
SOURCE_FILES = (
    "allocation.py", "pipeline.py", "layer_profile.py", "qwen_eval.py",
    "records.py", "report.py", "transfers.py", "windows.py", "model_config.py",
    "server_cli.py", "followup.py",
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode("utf-8")).hexdigest()


def atomic_write(path, writer):
    """Replace a checkpoint only after its temporary file has been closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False,
        mode="w", encoding="utf-8", newline="",
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, obj):
    atomic_write(path, lambda f: f.write(json_text(obj) + "\n"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze_json(path, obj):
    """A rerun may repeat a selection, but it may not replace it."""
    if path.exists():
        prior = load_json(path)
        if json_text(prior) != json_text(obj):
            raise ValueError(f"{path.name} is already locked to a different run or selection.")
    else:
        save_json(path, obj)


def save_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def read_csv(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return parse_csv(handle, fields, Path(path).name)


def profile_inputs_frozen(root):
    return any((root / name).exists() for name in ("search_plan.json", "policies.json", "test_started.json"))


def parse_csv(handle, fields, name):
    reader = csv.DictReader(handle)
    if tuple(reader.fieldnames or ()) != tuple(fields):
        raise ValueError(f"Unexpected columns in {name}. Use the original CSV export.")
    rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Incomplete CSV row in {name}.")
    return rows


class PauseRun(Exception):
    """The configured run period was reached. Committed rows remain reusable."""


class RunBudget:
    def __init__(self, max_minutes):
        if not isinstance(max_minutes, (int, float)) or not math.isfinite(max_minutes) or max_minutes < 0:
            raise ValueError("MAX_GPU_MINUTES must be nonnegative (0 means no notebook time cap).")
        self.deadline = monotonic() + 60 * max_minutes if max_minutes else None

    def check(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            raise PauseRun("Configured GPU time reached. Rerun this notebook to resume.")


class Workspace:
    def __init__(self, root, train_documents=8, chunk_tokens=128, *,
                 model_spec=None, single_gpu=False, pilot=False, profile_layers=None):
        if type(train_documents) is not int or train_documents not in (4, 8):
            raise ValueError("TRAIN_DOCUMENTS must be 8, or 4 for the smaller shared profile.")
        if type(chunk_tokens) is not int or chunk_tokens not in (64, 128):
            raise ValueError("CHUNK_TOKENS must be 128, or 64 for the smaller shared chunk.")
        self.model_spec = model_spec or QWEN
        self.n_layers = self.model_spec.n_layers
        self.fp16 = Policy((16,) * self.n_layers, (16,) * self.n_layers)
        self.all4 = Policy((4,) * self.n_layers, (4,) * self.n_layers)
        self.pilot = pilot
        self.profile_ranges = self.model_spec.profiling_ranges(single_gpu)
        if profile_layers is not None:
            if not pilot or not profile_layers or not set(profile_layers) <= set(range(self.n_layers)):
                raise ValueError("Partial layer selection is only supported in an isolated pilot.")
            self.profile_ranges = {1: tuple(sorted(set(profile_layers)))}
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_tokens = chunk_tokens
        self.counts = ({split: 2 for split in ("train", "validation", "test")} if pilot
                       else {"train": train_documents, **COUNTS})
        self.manifest_path = self.root / f"manifest_train{self.counts['train']}.json"
        if self.manifest_path.exists():
            self.manifest = load_json(self.manifest_path)
        else:
            self.manifest = build_manifest(
                self.model_spec.model_id, self.model_spec.revision, train_documents=self.counts["train"],
                validation_documents=self.counts["validation"], test_documents=self.counts["test"],
                sequence_tokens=SEQUENCE, seed=42,
                model_path=self.model_spec.model_path, local_files_only=self.model_spec.local_files_only,
            )
            save_json(self.manifest_path, self.manifest)
        self._validate_manifest()
        source_root = Path(__file__).parent
        source = {name: (source_root / name).read_text(encoding="utf-8") for name in SOURCE_FILES}
        self.protocol_id = digest({
            "sources": source, "manifest": self.manifest,
            "prefix_tokens": PREFIX, "chunk_tokens": chunk_tokens,
            "model_configuration": self.model_spec.identity(), "pilot": pilot,
            "profile_ranges": {str(k): list(v) for k, v in self.profile_ranges.items()},
        })
        self._scorer = None

    def _validate_manifest(self):
        expected = {
            "manifest_version": 1, "model_id": self.model_spec.model_id, "model_revision": self.model_spec.revision,
            "dataset_id": DATASET_ID, "dataset_configuration": DATASET_CONFIGURATION,
            "dataset_revision": DATASET_REVISION, "sequence_tokens": SEQUENCE,
            "seed": 42, "document_counts": self.counts,
        }
        if any(self.manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("The data manifest has an incompatible model or sequence definition.")
        splits = self.manifest["splits"]
        if set(splits) != set(self.counts):
            raise ValueError("Unexpected manifest splits.")
        seen_ids, seen_tokens = set(), set()
        for split, count in self.counts.items():
            items = splits[split]
            if len(items) != count or len({item["document_id"] for item in items}) != count:
                raise ValueError(f"{split}: expected {count} distinct documents.")
            for item in items:
                tokens = item["tokens"]
                if (not isinstance(item["id"], str) or not item["id"] or item["id"] in seen_ids
                        or not isinstance(item["document_id"], str)
                        or not item["document_id"].startswith(split + ":")
                        or type(item["start"]) is not int or item["start"] < 0
                        or len(tokens) != SEQUENCE or any(type(token) is not int or not 0 <= token < self.model_spec.vocab_size
                                                         for token in tokens)):
                    raise ValueError(f"{split}: invalid window in manifest.")
                seen_ids.add(item["id"])
                token_key = tuple(tokens)
                if token_key in seen_tokens:
                    raise ValueError("The manifest repeats a token window.")
                seen_tokens.add(token_key)

    def windows(self, split):
        return self.manifest["splits"][split]

    def scorer(self):
        if self._scorer is None:
            from .qwen_eval import QwenScorer

            self._scorer = QwenScorer(self.model_spec.model_id, self.model_spec.revision,
                                      PREFIX, self.chunk_tokens, model_spec=self.model_spec)
        return self._scorer

    def validate_policy(self, policy):
        if len(policy.w) != self.n_layers or len(policy.kv) != self.n_layers:
            raise ValueError("Policy layer count belongs to another model.")
        return policy

    def load_plan_file(self, filename):
        path = self.root / filename
        if not path.exists():
            raise FileNotFoundError(f"{filename} is missing. Complete the prerequisite notebook first.")
        result = load_json(path)
        if result.get("protocol_id") != self.protocol_id:
            raise ValueError(f"{filename} comes from a different notebook version or data configuration.")
        policies = list(result.get("policies", {}).values())
        if "independent" in result:
            policies.append(result["independent"])
        for values in result.get("candidates", {}).values():
            policies.extend(values)
        for key in ("sensitivity_candidates", "interaction_candidates"):
            policies.extend(result.get(key, []))
        for raw in policies:
            self.validate_policy(Policy.from_json(raw))
        return result

    def check_gpu(self, budget):
        budget.check()
        scorer = self.scorer()
        path = self.root / "smoke" / f"gpu_{self.protocol_id[:12]}_{digest(scorer.environment())[:16]}.json"
        if not path.exists():
            save_json(path, scorer.smoke(self.windows("train")[0]["tokens"]))


@dataclass(frozen=True)
class DocumentScore:
    nll_sum: float
    n_tokens: int
    seconds: float

    def __post_init__(self):
        if (not math.isfinite(self.nll_sum) or self.nll_sum < 0 or self.n_tokens != SCORED
                or not math.isfinite(self.seconds) or self.seconds < 0):
            raise ValueError("Invalid document score: expected finite loss/time and 768 scored tokens.")

    @property
    def nll(self):
        return self.nll_sum / self.n_tokens


def score_window(scorer, window):
    start = monotonic()
    nll_sum, count = scorer.score(window["tokens"])
    return DocumentScore(float(nll_sum), int(count), monotonic() - start)


VRAM_FIELDS = ("peak_allocated_mib", "peak_reserved_mib")
SCORE_FIELDS = (
    "protocol_id", "policy", "window_id", "nll_sum", "n_tokens", "seconds", "measured_by", *VRAM_FIELDS,
)


class ScoreCache:
    """One cache per data split and compatible GPU/software signature."""

    def __init__(self, workspace, split, stage):
        self.ws = workspace
        self.split = split
        self.stage = stage
        self.scorer = workspace.scorer()
        self.environment = self.scorer.environment()
        self.signature = digest(self.environment)
        self.windows = workspace.windows(split)
        self.path = workspace.root / "scores" / f"{split}_{self.signature[:16]}.csv"
        self.rows = read_csv(self.path, SCORE_FIELDS) if self.path.exists() else []
        self.index = {}
        self.owners = {}
        self.vram = {}
        expected_ids = {window["id"] for window in self.windows}
        for row in self.rows:
            key = (row["policy"], row["window_id"])
            if row["protocol_id"] != workspace.protocol_id or row["window_id"] not in expected_ids:
                raise ValueError(f"Incompatible protocol or window in {self.path.name}.")
            if key in self.index:
                raise ValueError(f"Duplicate score in {self.path.name}: {key}")
            self.index[key] = DocumentScore(float(row["nll_sum"]), int(row["n_tokens"]), float(row["seconds"]))
            if row["measured_by"] not in {"core_validation", "optional_validation", "test", "run09", "pilot_validation", "pilot_test"}:
                raise ValueError(f"Unknown scoring stage in {self.path.name}.")
            self.owners[key] = row["measured_by"]
            self.vram[key] = {field: float(row[field]) if row[field] else None for field in VRAM_FIELDS}
            if any(value is not None and (not math.isfinite(value) or value < 0)
                   for value in self.vram[key].values()):
                raise ValueError(f"Invalid VRAM measurement in {self.path.name}.")
        self.new_documents = 0
        self.new_seconds = 0.0

    def evaluate(self, policy, budget):
        self.ws.validate_policy(policy)
        missing = [item for item in self.windows if (policy.key, item["id"]) not in self.index]
        if missing:
            budget.check()
            start = monotonic()
            self.scorer.apply_policy(policy.w, policy.kv)
            switch_seconds = monotonic() - start
            print(f"{self.split}: {len(missing)} remaining for {policy.key}", flush=True)
            for item in missing:
                budget.check()
                measured = score_window(self.scorer, item)
                measured = DocumentScore(measured.nll_sum, measured.n_tokens, measured.seconds + switch_seconds)
                switch_seconds = 0.0
                peaks = self.scorer.runtime_stats()
                row = {"protocol_id": self.ws.protocol_id, "policy": policy.key, "window_id": item["id"],
                       "nll_sum": measured.nll_sum, "n_tokens": measured.n_tokens, "seconds": measured.seconds,
                       "measured_by": self.stage, **peaks}
                self.rows.append(row)
                try:
                    save_csv(self.path, SCORE_FIELDS, self.rows)
                except BaseException:
                    self.rows.pop()
                    raise
                self.index[(policy.key, item["id"])] = measured
                self.owners[(policy.key, item["id"])] = self.stage
                self.vram[(policy.key, item["id"])] = peaks
                self.new_documents += 1
                self.new_seconds += measured.seconds
        return {item["id"]: self.index[(policy.key, item["id"])] for item in self.windows}


def average_nll(documents):
    return math.fsum(score.nll_sum for score in documents.values()) / sum(
        score.n_tokens for score in documents.values()
    )
