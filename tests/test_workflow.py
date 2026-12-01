"""Regression checks for the shared Colab entry points."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.allocation import FP16, Policy
from src.layer_profile import PROFILE_FIELDS, load_sessions, complete_layers, run_profile
from src.pipeline import CORE_LOCK, OPTIONAL_LOCK, TEST_LOCK, _record_c_proposal, run_optional, run_search, run_test
from src.records import (COUNTS, MODEL_ID, MODEL_REVISION, SCORED, Workspace, RunBudget,
                         load_json, read_csv, save_json)
from src.transfers import export_test_inputs, import_profiles, import_test_inputs
from src.windows import DATASET_CONFIGURATION, DATASET_ID, DATASET_REVISION


def fake_manifest(train_documents):
    counts = {"train": train_documents, **COUNTS}
    return {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "seed": 42, "sequence_tokens": 1024,
        "manifest_version": 1, "dataset_id": DATASET_ID, "dataset_configuration": DATASET_CONFIGURATION,
        "dataset_revision": DATASET_REVISION, "document_counts": counts,
        "splits": {
            split: [{"id": f"{split}-{i}", "document_id": f"{split}:{i}", "start": 0,
                     "tokens": [100 * stage + i + 1] * 1024} for i in range(count)]
            for stage, (split, count) in enumerate(counts.items())
        },
    }


class FakeScorer:
    def __init__(self):
        self.calls = 0
        self.fail_at = None
        self.w = FP16.w
        self.kv = FP16.kv

    def apply_policy(self, w, kv):
        self.w, self.kv = w, kv

    def score(self, token_ids):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("simulated termination")
        nll = 4.0 + token_ids[0] / 1000
        for i, (w, kv) in enumerate(zip(self.w, self.kv)):
            nll += ((16 - w) * (i + 1) + (16 - kv) * (28 - i)) / 100000
            nll += (16 - w) * (16 - kv) * (i + 1) / 10000000
        return nll * SCORED, SCORED

    def environment(self):
        return {"gpu": "synthetic", "torch": "test", "chunk_tokens": 128}

    def smoke(self, tokens):
        return {"checked": len(tokens)}

    def runtime_stats(self):
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}


class ColabWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        with patch("src.records.build_manifest", return_value=fake_manifest(4)):
            self.ws = Workspace(Path(self.scratch.name), train_documents=4)
        self.fake = FakeScorer()
        self.ws._scorer = self.fake
        self.budget = RunBudget(0)

    def test_complete_workflow_with_interrupted_runner(self):
        self.fake.fail_at = 26
        with self.assertRaisesRegex(RuntimeError, "simulated termination"):
            run_profile(self.ws, 1, self.budget)
        initial = read_csv(self.ws.root / "profile_01.csv", PROFILE_FIELDS)
        completed = complete_layers(self.ws, 1, load_sessions(self.ws, 1, initial))
        self.assertTrue(0 in completed and 6 not in completed)
        self.fake.fail_at = None
        for runner in range(1, 5):
            run_profile(self.ws, runner, self.budget)
        count = self.fake.calls
        run_profile(self.ws, 1, self.budget)
        self.assertEqual(count, self.fake.calls)
        locked = run_search(self.ws, self.budget, prepare_optional_c=True)
        self.assertEqual(set(locked["policies"]), {"independent", "sensitivity", "interaction"})
        with self.assertRaises(FileNotFoundError):
            run_test(self.ws, self.budget)
        self.assertFalse((self.ws.root / TEST_LOCK).exists())
        csv_path = self.ws.root / "profile_01.csv"
        import_profiles(self.ws, {"profile_01.csv": csv_path.read_bytes()}, replace=True)
        with self.assertRaisesRegex(ValueError, "search inputs are frozen"):
            run_profile(self.ws, 1, self.budget, rerun_layers=[0])
        changed_rows = csv_path.read_text(encoding="utf-8").splitlines()
        changed_rows[-1] = changed_rows[-1].rsplit(",", 1)[0] + ",1"
        with self.assertRaisesRegex(ValueError, "search inputs are frozen"):
            import_profiles(self.ws, {"profile_01.csv": "\n".join(changed_rows).encode()}, replace=True)
        independent = Policy.from_json(locked["policies"]["independent"])
        drop = independent.w.index(8)
        adds = [i for i, bit in enumerate(independent.w) if bit == 4][:4]
        reply = json.dumps([{"w_swap": [drop, promote], "kv_swap": None} for promote in adds])
        prompt_path = self.ws.root / "optional_c_prompt.txt"
        correct_prompt = prompt_path.read_bytes()
        prompt_path.write_text("copied from the wrong run", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exact optional C prompt"):
            run_optional(self.ws, self.budget, "test-LLM", reply)
        prompt_path.write_bytes(correct_prompt)
        with self.assertRaises(ValueError):
            run_optional(self.ws, self.budget, "test-LLM", "not JSON")
        c = run_optional(self.ws, self.budget, "test-LLM", reply, attempt=2)
        self.assertEqual(set(c["policies"]), {"formula_c", "llm_c"})
        self.assertEqual(c["llm_attempts"], 2)
        self.assertGreater(c["validation_cost"]["reused_documents"], 0)
        self.assertLessEqual(c["validation_cost"]["measured_documents"], 64)
        archive = export_test_inputs(self.ws)
        other = self.ws.root / "different_drive"
        other.mkdir()
        broken_bundle = BytesIO()
        with ZipFile(archive) as saved, ZipFile(broken_bundle, "w") as broken:
            for name in saved.namelist():
                payload = saved.read(name)
                if name == OPTIONAL_LOCK:
                    payload = json.dumps({**json.loads(payload), "core_lock_id": "another-run"})
                broken.writestr(name, payload)
        with self.assertRaisesRegex(ValueError, "different B run"):
            import_test_inputs(other, 4, broken_bundle.getvalue())
        self.assertEqual(list(other.iterdir()), [])
        import_test_inputs(other, 4, archive.read_bytes())
        remote = Workspace(other, train_documents=4)
        remote._scorer = self.fake
        with patch("src.report.write_report") as save:
            def fake_report(output, records):
                save_json(output / "results.json", records)
                for name in ("summary.csv", "contrasts.csv", "experiment_A.png",
                             "experiment_B.png", "experiment_C.png"):
                    (output / name).write_bytes(b"report")

            save.side_effect = fake_report
            output = run_test(remote, self.budget)
            result = save.call_args.args[1]
        with patch.object(remote, "scorer", side_effect=AssertionError("completed stage should not reload model")):
            self.assertEqual(run_test(remote, self.budget), output)
            (output / "experiment_B.png").unlink()
            with patch("src.report.write_report", side_effect=fake_report) as repair:
                self.assertEqual(run_test(remote, self.budget), output)
                self.assertTrue((output / "experiment_B.png").is_file())
                repair.assert_called_once()
        self.assertEqual(set(result["contrasts"]),
                         {"interaction_A", "gain_B", "gain_B_vs_independent",
                          "gain_sensitivity_vs_independent", "gain_C"})
        self.assertTrue(all(item["n_documents"] == 32 and item["n_tokens"] == 32 * SCORED
                            for item in result["scores"].values()))
        with self.assertRaisesRegex(ValueError, "already locked"):
            run_test(remote, self.budget, mode="uniform_A_only")
        broken = load_json(other / OPTIONAL_LOCK)
        broken["core_lock_id"] = "another-run"
        save_json(other / OPTIONAL_LOCK, broken)
        with self.assertRaisesRegex(ValueError, "different B run"):
            run_test(remote, self.budget)
        broken_core = load_json(other / CORE_LOCK)
        broken_core["policies"]["independent"] = FP16.to_json()
        save_json(other / CORE_LOCK, broken_core)
        with self.assertRaisesRegex(ValueError, "14 INT4"):
            run_test(remote, self.budget)

    def test_identical_invalid_replies_count_as_two_attempts(self):
        independent = Policy((4,) * 14 + (8,) * 14, (4,) * 14 + (8,) * 14)
        for attempt in (1, 2):
            with self.assertRaisesRegex(ValueError, "proposal rejected"):
                _record_c_proposal(self.ws, "test-LLM", "bad", attempt, "core", independent, "prompt")
        with self.assertRaisesRegex(ValueError, "already rejected"):
            _record_c_proposal(self.ws, "test-LLM", "different", 2, "core", independent, "prompt")

    def test_repair_resumes_and_upload_uses_runner_content(self):
        original = run_profile(self.ws, 2, self.budget)
        import_profiles(self.ws, {"profile_02 (1).csv": original.read_bytes()}, replace=True)
        self.fake.fail_at = self.fake.calls + 24
        with self.assertRaisesRegex(RuntimeError, "simulated termination"):
            run_profile(self.ws, 2, self.budget, rerun_layers=[7, 8])
        self.fake.fail_at = None
        calls = self.fake.calls
        run_profile(self.ws, 2, self.budget, rerun_layers=[7, 8])
        self.assertEqual(self.fake.calls - calls, 22)
        calls = self.fake.calls
        run_profile(self.ws, 2, self.budget, rerun_layers=[7, 8])
        self.assertEqual(self.fake.calls, calls)

    def test_fallback_locks_test_before_any_search(self):
        with patch("src.report.write_report") as save:
            run_test(self.ws, self.budget, mode="uniform_A_only")
        result = save.call_args.args[1]
        self.assertEqual(set(result["scores"]), {"fp16", "w4_only", "kv4_only", "all4"})
        with self.assertRaisesRegex(ValueError, "already opened"):
            run_search(self.ws, self.budget)


if __name__ == "__main__":
    unittest.main()
