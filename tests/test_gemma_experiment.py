"""Exercise Gemma locks, interrupted resume, fit rejection, and raw-score auditing."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.gemma_experiment import (
    COUNTS, GemmaExperiment, MODEL_SPECS, SCORE_FIELDS, audit,
)
from src.records import digest, load_json, read_csv, save_csv, save_json
from src.windows import DATASET_CONFIGURATION, DATASET_ID, DATASET_REVISION


def manifest():
    return {
        **MODEL_SPECS["e2b"], "manifest_version": 1, "dataset_id": DATASET_ID,
        "dataset_configuration": DATASET_CONFIGURATION, "dataset_revision": DATASET_REVISION,
        "seed": 42, "sequence_tokens": 1024, "document_counts": COUNTS,
        "splits": {
            split: [{"id": f"{split}:{i:06d}:000000", "document_id": f"{split}:{i:06d}",
                     "start": 0, "tokens": [stage * 100 + i + 1] * 1024}
                    for i in range(count)]
            for stage, (split, count) in enumerate(COUNTS.items())
        },
    }


class FakeScorer:
    n_layers, n_kv_units = 4, 2
    w_costs, kv_costs, kv_sources = (128,) * 4, (256,) * 2, (0, 1, 0, 1)
    kv_producer_layers = (0, 1)

    def __init__(self, root, prefix_tokens=256, budget_sequence_tokens=1024):
        self.root, self.calls, self.fail_at = Path(root), 0, None
        self.prefix_tokens, self.chunk_tokens = prefix_tokens, 128
        self.budget_sequence_tokens = budget_sequence_tokens
        self.config = SimpleNamespace(bos_token_id=0, vocab_size=4096)
        self.free_mib = 8192
        self.w, self.kv = (16,) * 4, (16,) * 2
        self.test_calls = 0
        self.scored_inputs, self.smoke_inputs = [], []

    def apply_policy(self, w, kv):
        self.w, self.kv = tuple(w), tuple(kv)

    def score(self, token_ids):
        self.calls += 1
        self.scored_inputs.append(tuple(token_ids))
        if self.calls == self.fail_at:
            raise RuntimeError("simulated interruption")
        if token_ids[self.prefix_tokens] >= 201:
            if not (self.root / "selection-lock.json").exists():
                raise AssertionError("test scored before selection was frozen")
            if not (self.root / "test-start-lock.json").exists():
                raise AssertionError("test scored before test inputs were frozen")
            self.test_calls += 1
        nll = 2.0 + token_ids[self.prefix_tokens] / 10000
        for i, bit in enumerate(self.w):
            nll += (16 - bit) * (i + 1) / 1000
            nll += (16 - bit) * (16 - self.kv[self.kv_sources[i]]) * (i + 1) / 100000
        nll += sum((16 - bit) * (i + 1) / 1000 for i, bit in enumerate(self.kv))
        count = len(token_ids) - self.prefix_tokens
        return nll * count, count

    def geometry(self):
        return {"n_layers": 4, "n_kv_units": 2, "kv_producer_layers": [0, 1],
                "budget_sequence_tokens": self.budget_sequence_tokens}

    def environment(self):
        return {"model": "synthetic", "gpu": "synthetic", "dtype": "bfloat16",
                "chunk_tokens": 128, "prefix_tokens": self.prefix_tokens}

    def runtime_stats(self):
        return {"peak_allocated_mib": 1000, "peak_reserved_mib": 1200,
                "free_mib": self.free_mib, "total_mib": 24576}

    def smoke(self, token_ids):
        self.smoke_inputs.append(tuple(token_ids))
        return {"cache_qdq_and_append": True, "smoke_tokens": min(24, len(token_ids))}


class GemmaExperimentTest(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.scorer = FakeScorer(self.root)
        self.experiment = GemmaExperiment(self.root, "e2b", self.scorer, manifest(), {"synthetic": "v1"})

    def test_interrupted_resume_audit_and_no_rescoring(self):
        self.assertEqual(self.experiment.preflight()["status"], "passed")
        self.scorer.fail_at = 20
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.experiment.run()
        rows_before = read_csv(self.root / "train-document-scores.csv", SCORE_FIELDS)
        self.assertGreater(len(rows_before), 0)
        self.assertEqual(self.scorer.test_calls, 0)
        self.scorer.fail_at = None
        report = self.experiment.run()
        self.assertEqual(report, audit(self.root))
        rows_after = read_csv(self.root / "train-document-scores.csv", SCORE_FIELDS)
        self.assertEqual(rows_after[:len(rows_before)], rows_before)
        self.assertEqual(len(rows_after), (1 + 2 * 4 + 2) * 8)
        self.assertEqual(report["scores"]["bf16"]["n_tokens"], 32 * 768)
        self.assertEqual(self.scorer.test_calls, report["test_document_evaluations"])
        calls_before = self.scorer.calls
        self.assertEqual(self.experiment.run(), report)
        self.assertEqual(self.scorer.calls, calls_before)
        for item in report["contrasts"].values():
            self.assertLessEqual(item["low"], item["high"])

    def test_low_memory_gate_blocks_full_experiment(self):
        self.scorer.free_mib = 1024
        gate = self.experiment.preflight()
        self.assertEqual(gate["status"], "failed")
        self.assertIn("require 1536", gate["error"]["message"])
        with self.assertRaisesRegex(ValueError, "Preflight did not pass"):
            self.experiment.run()
        self.assertFalse((self.root / "train-document-scores.csv").exists())

    def test_changed_source_cannot_resume(self):
        with self.assertRaisesRegex(ValueError, "already locked"):
            GemmaExperiment(self.root, "e2b", self.scorer, manifest(), {"synthetic": "v2"})

    def test_audit_rejects_tampered_raw_test_score(self):
        self.experiment.run()
        path = self.root / "test-document-scores.csv"
        rows = read_csv(path, SCORE_FIELDS)
        rows[0]["nll_sum"] = str(float(rows[0]["nll_sum"]) + 10)
        save_csv(path, SCORE_FIELDS, rows)
        with self.assertRaisesRegex(ValueError, "means or paired intervals"):
            audit(self.root)

    def test_profile_scores_cannot_be_regenerated_after_selection(self):
        self.experiment.run()
        path = self.root / "train-document-scores.csv"
        save_csv(path, SCORE_FIELDS, read_csv(path, SCORE_FIELDS)[1:])
        calls = self.scorer.calls
        with self.assertRaisesRegex(ValueError, "Frozen train inputs"):
            self.experiment.run()
        self.assertEqual(self.scorer.calls, calls)

    def test_audit_rejects_tampered_export(self):
        self.experiment.run()
        path = self.root / "summary.csv"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("bf16,", "wrong,", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Reported CSV differs"):
            audit(self.root)

    def test_false_smoke_check_blocks_gate(self):
        self.scorer.smoke = lambda tokens: {"cache_checked": False}
        gate = self.experiment.preflight()
        self.assertEqual(gate["status"], "failed")
        self.assertEqual(self.scorer.calls, 0)

    def test_peak_memory_estimate_controls_gate(self):
        measurements = self.scorer.runtime_stats()
        measurements["estimated_min_free_mib"] = 1000
        self.scorer.runtime_stats = lambda: measurements
        self.assertEqual(self.experiment.preflight()["status"], "failed")

    def test_completed_test_scores_cannot_be_regenerated(self):
        self.experiment.run()
        path = self.root / "test-document-scores.csv"
        save_csv(path, SCORE_FIELDS, read_csv(path, SCORE_FIELDS)[1:])
        calls = self.scorer.calls
        with self.assertRaisesRegex(ValueError, "Frozen test inputs"):
            self.experiment.run()
        self.assertEqual(self.scorer.calls, calls)

    def test_duplicate_article_manifest_is_rejected(self):
        changed = manifest()
        changed["splits"]["train"][1]["document_id"] = changed["splits"]["train"][0]["document_id"]
        with self.assertRaisesRegex(ValueError, "Repeated or invalid article"):
            GemmaExperiment(self.root, "e2b", self.scorer, changed, {"synthetic": "v1"})

    def test_bos_keeps_raw_windows_and_all_768_targets(self):
        root = self.root / "bos"
        scorer = FakeScorer(root, prefix_tokens=257, budget_sequence_tokens=1025)
        raw = manifest()
        experiment = GemmaExperiment(root, "e2b", scorer, raw, {"synthetic": "v1"}, input_format="bos")
        self.assertEqual(load_json(root / "manifest.json"), raw)
        self.assertEqual(experiment.protocol["version"], 2)
        self.assertEqual(experiment.protocol["bos_token_id"], scorer.config.bos_token_id)
        self.assertEqual(experiment.protocol["raw_sequence_tokens"], 1024)
        self.assertEqual(experiment.protocol["sequence_tokens"], 1025)
        for split in COUNTS:
            for original, formatted in zip(raw["splits"][split], experiment.windows[split]):
                self.assertEqual(formatted["tokens"], [0, *original["tokens"]])
                self.assertEqual(formatted["tokens"].count(0), 1)
                self.assertEqual(formatted["tokens"][257:], original["tokens"][256:])
                self.assertEqual(len(formatted["tokens"][257:]), 768)
        report = experiment.run()
        self.assertEqual(report, audit(root))
        self.assertEqual(report["scores"]["bf16"]["n_tokens"], 32 * 768)
        self.assertTrue(scorer.smoke_inputs)
        self.assertTrue(all(len(tokens) == 1025 and tokens[0] == 0 and tokens.count(0) == 1
                            for tokens in [*scorer.smoke_inputs, *scorer.scored_inputs]))
        self.assertEqual(load_json(root / "manifest.json"), raw)

    def test_frozen_format_cannot_change_even_with_identical_source_hashes(self):
        scorer = FakeScorer(self.root, prefix_tokens=257, budget_sequence_tokens=1025)
        with self.assertRaisesRegex(ValueError, "already locked"):
            GemmaExperiment(self.root, "e2b", scorer, manifest(), {"synthetic": "v1"}, input_format="bos")

    def test_invalid_loaded_bos_is_rejected(self):
        for index, bos in enumerate((None, True, -1, 4096, [0])):
            with self.subTest(bos=bos):
                root = self.root / f"invalid-{index}"
                scorer = FakeScorer(root, prefix_tokens=257, budget_sequence_tokens=1025)
                scorer.config.bos_token_id = bos
                with self.assertRaisesRegex(ValueError, "BOS must be"):
                    GemmaExperiment(root, "e2b", scorer, manifest(), {"synthetic": "v1"}, input_format="bos")

    def test_bos_rejects_legacy_cache_budget(self):
        scorer = FakeScorer(self.root / "bad-budget", prefix_tokens=257)
        with self.assertRaisesRegex(ValueError, "KV budget sequence length"):
            GemmaExperiment(scorer.root, "e2b", scorer, manifest(), {"synthetic": "v1"}, input_format="bos")

    def test_version_one_no_bos_archive_still_audits(self):
        # Construct a legacy fixture before collecting any scores. A v1 archive
        # has only the effective 1024/256 lengths and no formatting metadata.
        legacy = self.experiment.protocol.copy()
        for key in ("input_format", "bos_token_id", "vocab_size", "raw_sequence_tokens",
                    "raw_prefix_tokens", "scored_tokens", "input_windows_id"):
            legacy.pop(key)
        legacy["version"] = 1
        self.experiment.protocol = legacy
        self.experiment.protocol_id = digest(legacy)
        save_json(self.root / "protocol.json", legacy)
        report = self.experiment.run()
        self.assertEqual(audit(self.root), report)
        self.assertEqual(load_json(self.root / "protocol.json"), legacy)


if __name__ == "__main__":
    unittest.main()
