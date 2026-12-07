"""CPU-only Llama checks for the shared profiling and allocation workflow."""

import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.allocation import Policy, rank_candidates
from src.followup import archived_article_ids, run_fresh
from src.layer_profile import PROFILE_FIELDS, complete_layers, load_sessions, merge_profiles, run_profile
from src.model_config import LLAMA, QWEN
from src.pipeline import (
    CORE_LOCK, OPTIONAL_LOCK, SEARCH_PLAN, TEST_LOCK, _test_policies, run_optional,
    run_search, run_test,
)
from src.records import COUNTS, SCORED, RunBudget, Workspace, load_json, read_csv, save_json
from src.server_cli import execute, parser
from src.windows import DATASET_CONFIGURATION, DATASET_ID, DATASET_REVISION


def fake_manifest(model_id, revision, train_documents, validation_documents, test_documents,
                  sequence_tokens, seed, **kwargs):
    counts = {"train": train_documents, "validation": validation_documents, "test": test_documents}
    stage_ids = {"train": 1, "validation": 100, "test": 1000}
    return {
        "model_id": model_id, "model_revision": revision, "seed": seed,
        "sequence_tokens": sequence_tokens, "manifest_version": 1,
        "dataset_id": DATASET_ID, "dataset_configuration": DATASET_CONFIGURATION,
        "dataset_revision": DATASET_REVISION, "document_counts": counts,
        "splits": {
            split: [{"id": f"{split}-{i}", "document_id": f"{split}:{i}", "start": i,
                     "tokens": [stage_ids[split] + i] * sequence_tokens} for i in range(count)]
            for split, count in counts.items()
        },
    }


class FakeLlamaScorer:
    def __init__(self):
        self.calls = 0
        self.fail_at = None
        self.w = (16,) * LLAMA.n_layers
        self.kv = (16,) * LLAMA.n_layers

    def apply_policy(self, w, kv):
        self.w, self.kv = tuple(w), tuple(kv)

    def score(self, token_ids):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("synthetic interruption")
        value = 1.75 + (token_ids[0] % 97) / 10000
        for i, (w, kv) in enumerate(zip(self.w, self.kv)):
            value += (16 - w) * (i + 1) / 100000
            value += (16 - kv) * (LLAMA.n_layers - i) / 110000
            value += (16 - w) * (16 - kv) * (i + 1) / 10000000
        return value * SCORED, SCORED

    def environment(self):
        return {"gpu": "synthetic-cpu", "torch": "test", "chunk_tokens": 128}

    def smoke(self, tokens):
        return {"checked_tokens": len(tokens)}

    def runtime_stats(self):
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}


def make_fresh_manifest(ws, excluded):
    return {
        "model": ws.model_spec.identity(), "dataset_revision": DATASET_REVISION, "seed": 20261202,
        "excluded_articles": sorted(excluded),
        "windows": [{"id": f"fresh:train:fresh-{i}", "document_id": f"train:fresh-{i}",
                     "start": i, "tokens": [5000 + i] * 1024} for i in range(32)],
        "selection": "synthetic test panel",
        "reconstruction_limit": "Synthetic test panel; no model scores are archived.",
    }


class LlamaWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.budget = RunBudget(0)
        self.scorer = FakeLlamaScorer()
        with patch("src.records.build_manifest", side_effect=fake_manifest):
            self.ws = Workspace(self.root, train_documents=4, model_spec=LLAMA, single_gpu=True)
        self.ws._scorer = self.scorer

    def test_llama_profile_search_optional_c_test_and_run09_resume(self):
        self.assertEqual(self.ws.n_layers, 16)
        self.assertEqual(tuple(self.ws.profile_ranges), (1,))
        self.assertEqual(tuple(self.ws.profile_ranges[1]), tuple(range(16)))

        # A condition checkpoint survives an interrupted layer; a complete profile resumes without rescoring.
        self.scorer.fail_at = 14
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            run_profile(self.ws, 1, self.budget, smoke=False)
        rows = read_csv(self.root / "profile_01.csv", PROFILE_FIELDS)
        self.assertTrue(any(row["condition"] == "w8" and row["layer"] == "0" for row in rows))
        self.scorer.fail_at = None
        run_profile(self.ws, 1, self.budget, smoke=False)
        rows = read_csv(self.root / "profile_01.csv", PROFILE_FIELDS)
        sessions = load_sessions(self.ws, 1, rows)
        self.assertEqual(set(complete_layers(self.ws, 1, sessions)), set(range(16)))
        calls = self.scorer.calls
        run_profile(self.ws, 1, self.budget, smoke=False)
        self.assertEqual(self.scorer.calls, calls)

        effects, _ = merge_profiles(self.ws)
        self.assertEqual(set(effects), set(range(16)))
        independent, sensitivity, interaction = rank_candidates(effects)
        self.assertEqual(independent.w.count(8), 8)
        self.assertEqual(independent.kv.count(8), 8)
        for alternatives in (sensitivity, interaction):
            self.assertEqual(len(alternatives), 4)
            self.assertEqual(len(set(alternatives)), 4)
            for policy in alternatives:
                self.assertEqual((policy.w.count(4), policy.w.count(8)), (8, 8))
                self.assertEqual((policy.kv.count(4), policy.kv.count(8)), (8, 8))
                for original, chosen in ((independent.w, policy.w), (independent.kv, policy.kv)):
                    self.assertIn(sum(a != b for a, b in zip(original, chosen)), (0, 2))
        # 16 layers give 8*8 swaps per axis and all combined one-swap candidates.
        def one_swap_axis(bits):
            maps = [bits]
            for demote, bit in enumerate(bits):
                if bit != 8:
                    continue
                for promote, low_bit in enumerate(bits):
                    if low_bit == 4:
                        changed = list(bits)
                        changed[demote], changed[promote] = 4, 8
                        maps.append(tuple(changed))
            return maps

        w_maps, kv_maps = one_swap_axis(independent.w), one_swap_axis(independent.kv)
        candidates = {Policy(w, kv) for w, kv in product(w_maps, kv_maps)} - {independent}
        self.assertEqual(len(w_maps), 65)
        self.assertEqual(len(kv_maps), 65)
        self.assertEqual(len(candidates), 4224)
        from src.allocation import _one_swap_axis
        actual = {Policy(w, kv) for w, kv in product(
            (independent.w, *_one_swap_axis(independent.w)),
            (independent.kv, *_one_swap_axis(independent.kv)))} - {independent}
        self.assertEqual(actual, candidates)

        core = run_search(self.ws, self.budget, prepare_optional_c=True)
        self.assertEqual(core["profile_cost"]["sensitivity_nominal_conditions"], 33)
        self.assertEqual(core["profile_cost"]["interaction_nominal_conditions"], 49)
        self.assertLessEqual(core["validation_cost"]["conditions"], 9)
        self.assertLessEqual(core["validation_cost"]["measured_documents"], 9 * 16)
        prompt = (self.root / "optional_c_prompt.txt").read_text(encoding="utf-8")
        self.assertIn("meta-llama/Llama-3.2-1B", prompt)
        self.assertIn("eight 4-bit and eight 8-bit layers", prompt)
        self.assertIn("Layer indices are 0 through 15.", prompt)
        self.assertIn("15,", prompt)

        # C remains pending until a response is accepted or the user skips it; held-out test stays closed.
        self.assertIsNone(run_optional(self.ws, self.budget, "", ""))
        with self.assertRaises(FileNotFoundError):
            run_test(self.ws, self.budget)
        self.assertFalse((self.root / TEST_LOCK).exists())
        with self.assertRaises(FileNotFoundError):
            run_fresh(self.ws, self.budget)
        independent = Policy.from_json(core["policies"]["independent"])
        w_high = [i for i, bit in enumerate(independent.w) if bit == 8]
        w_low = [i for i, bit in enumerate(independent.w) if bit == 4]
        kv_high = [i for i, bit in enumerate(independent.kv) if bit == 8]
        kv_low = [i for i, bit in enumerate(independent.kv) if bit == 4]
        proposals = [{"w_swap": [w_high[i], w_low[i]],
                      "kv_swap": [kv_high[i], kv_low[i]] if i % 2 else None}
                     for i in range(4)]
        self.assertEqual(len({json.dumps(item, sort_keys=True) for item in proposals}), 4)
        with self.assertRaisesRegex(ValueError, "proposal rejected"):
            run_optional(self.ws, self.budget, "synthetic-llm", "not JSON", attempt=1)
        c = run_optional(self.ws, self.budget, "synthetic-llm", json.dumps(proposals), attempt=2)
        self.assertEqual(c["status"], "completed")
        self.assertEqual(len(c["candidates"]["llm_c"]), 4)
        self.assertLessEqual(c["validation_cost"]["conditions"], 9)

        policies, _ = _test_policies(self.ws, "A+B")
        unique = set(policies.values())
        self.assertLessEqual(len(unique), len(policies))
        with patch("src.report.write_report") as report:
            run_test(self.ws, self.budget)
        results = report.call_args.args[1]
        self.assertEqual(results["cost"]["test"]["conditions"], len(unique))
        self.assertEqual(results["cost"]["test"]["measured_documents"], len(unique) * 32)

        # Run 09 excludes the Qwen archive IDs and all current Llama articles; repeated runs reuse every score.
        archived = archived_article_ids()
        with patch("src.followup.fresh_manifest", side_effect=make_fresh_manifest), \
             patch("src.report._plot"):
            fresh_root = run_fresh(self.ws, self.budget)
            run09 = load_json(fresh_root / "results.json")
            saved_manifest = load_json(fresh_root / "manifest.json")
            self.assertTrue(archived <= set(saved_manifest["excluded_articles"]))
            run09_policies = {Policy.from_json(score["policy"]) for score in run09["scores"].values()}
            self.assertEqual(run09["unique_test_policies"], len(run09_policies))
            self.assertEqual(run09["test_document_evaluations"], run09["unique_test_policies"] * 32)
            calls = self.scorer.calls
            run_fresh(self.ws, self.budget)
            self.assertEqual(self.scorer.calls, calls)
            changed = dict(saved_manifest)
            changed["seed"] += 1
            save_json(fresh_root / "manifest.json", changed)
            with self.assertRaisesRegex(ValueError, "manifest belongs to another model"):
                run_fresh(self.ws, self.budget)

    def test_skipping_optional_c_locks_the_choice_without_opening_test(self):
        fake_core = {"protocol_id": self.ws.protocol_id, "prepare_optional_c": True}
        independent = Policy((4,) * 8 + (8,) * 8, (4,) * 8 + (8,) * 8)
        with patch("src.pipeline.load_core", return_value=(fake_core, {"independent": independent})):
            outcome = run_optional(self.ws, self.budget, "", "", skip=True)
        self.assertEqual(outcome["status"], "skipped")
        self.assertTrue((self.root / OPTIONAL_LOCK).exists())
        self.assertFalse((self.root / TEST_LOCK).exists())

    def test_cli_preflight_parser_and_cuda_readiness_guard(self):
        args = parser().parse_args(["preflight", "--model", "llama32-1b"])
        self.assertEqual(args.stage, "preflight")
        self.assertEqual(args.model, "llama32-1b")
        self.assertEqual(args.chunk_tokens, 128)
        with patch("src.server_cli.model_spec", return_value=LLAMA), \
             patch("src.server_cli.prepare_environment") as prepare, \
             patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                execute(args, self.root)
        prepare.assert_called_once()

    def test_manifest_checkpoint_and_policy_cannot_cross_model_or_protocol(self):
        plan = {"protocol_id": self.ws.protocol_id, "policies": {"independent": self.ws.fp16.to_json()}}
        save_json(self.root / "model_plan.json", plan)
        with self.assertRaisesRegex(ValueError, "Policy layer count belongs to another model"):
            self.ws.validate_policy(Policy((4,) * QWEN.n_layers, (4,) * QWEN.n_layers))
        with patch("src.records.build_manifest", side_effect=AssertionError("must reject existing manifest")):
            with self.assertRaisesRegex(ValueError, "incompatible model or sequence"):
                Workspace(self.root, train_documents=4, model_spec=QWEN, single_gpu=True)
        changed_protocol = Workspace(self.root, train_documents=4, chunk_tokens=64,
                                     model_spec=LLAMA, single_gpu=True)
        with self.assertRaisesRegex(ValueError, "different notebook version or data configuration"):
            changed_protocol.load_plan_file("model_plan.json")


if __name__ == "__main__":
    unittest.main()
