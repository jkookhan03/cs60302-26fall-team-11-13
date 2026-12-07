"""No GPU or model download: test the 7B workflow with synthetic scores."""

from argparse import Namespace
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.run_qwen7b import ServerWorkspace, run_stage, validate_model, validate_windows
from src.allocation import FP16, Policy
from src.pipeline import CORE_LOCK, TEST_LOCK
from src.records import RunBudget, load_json, save_json


MODEL_CONFIG = {"model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584,
                "num_attention_heads": 28, "num_key_value_heads": 4,
                "intermediate_size": 18944, "vocab_size": 152064}


class FakeScorer:
    def __init__(self):
        self.w, self.kv = FP16.w, FP16.kv
        self.calls = 0

    def apply_policy(self, w, kv):
        self.w, self.kv = w, kv

    def score(self, tokens):
        self.calls += 1
        loss = 3 + tokens[0] / 1000
        loss += sum(((16-w)*(i+1) + (16-kv)*(28-i)) / 1e5
                    + (16-w)*(16-kv)*(i+1) / 1e7 for i, (w, kv) in enumerate(zip(self.w, self.kv)))
        return loss * 768, 768

    def smoke(self, tokens):
        return {"fake_cpu_smoke": True}

    def environment(self):
        return {"gpu": "synthetic", "model": "7B-test", "dtype": "float16", "logits_projection_dtype": "fp32"}

    def runtime_stats(self):
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}


class Qwen7BTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        model = root / "model"
        model.mkdir()
        save_json(model / "config.json", MODEL_CONFIG)
        (model / "model.safetensors").write_bytes(b"synthetic test weights; never loaded")
        self.args = Namespace(output_dir=root / "run", model_dir=model, chunk_tokens=128,
                              train_documents=4, sdpa_backend="math", logits_precision="fp32",
                              stage="all", runner=None, candidate_rank=1)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(StringIO()))
        self.selected = []

        def select(rows, split, tokenize, count, sequence, seed):
            if split == "test":
                self.assertTrue((self.args.output_dir / CORE_LOCK).exists())
                self.assertTrue((self.args.output_dir / TEST_LOCK).exists())
            self.selected.append(split)
            return [{"id": f"{split}:{i:06d}:000000", "document_id": f"{split}:{i:06d}",
                     "start": 0, "tokens": [i + 1] * sequence} for i in range(count)]

        self.stack.enter_context(patch("scripts.run_qwen7b.select_windows", side_effect=select))
        self.stack.enter_context(patch("scripts.run_qwen7b._split_rows", return_value=[]))
        self.stack.enter_context(patch("transformers.AutoTokenizer.from_pretrained"))

    def test_fresh_allocation_diagnostic_and_test_resume(self):
        ws = ServerWorkspace(self.args, {"gpu_uuid": "GPU-fake"})
        fake = FakeScorer()
        ws._scorer = fake
        with self.assertRaisesRegex(ValueError, "Test windows require"):
            ws.windows("test")
        run_stage(ws, self.args, RunBudget(0))
        self.assertEqual(self.selected, ["train", "validation", "test"])
        lock = load_json(ws.root / CORE_LOCK)
        self.assertEqual(lock["protocol_id"], ws.protocol_id)
        for policy in lock["policies"].values():
            for bits in policy.values():
                self.assertEqual((bits.count(4), bits.count(8)), (14, 14))
        self.assertFalse((ws.root / "optional_c_prompt.txt").exists())
        diagnostic = load_json(ws.root / "diagnostics/rank1/results.json")
        self.assertEqual(len(diagnostic["window_ids"]), 16)
        self.assertIn("ci95", diagnostic["contrasts"]["swap_interaction"])
        reports = list((ws.root / "results/main").glob("*/results.json"))
        self.assertEqual(len(reports), 1)
        result = load_json(reports[0])
        self.assertIn("interaction_A", result["contrasts"])
        self.assertIn("gain_B", result["contrasts"])
        self.assertEqual(result["scores"]["independent"]["n_tokens"], 32 * 768)
        calls = fake.calls
        run_stage(ws, self.args, RunBudget(0))
        self.assertEqual(fake.calls, calls)

    def test_prepare_reads_no_test_and_loads_no_scorer(self):
        ws = ServerWorkspace(self.args, None)
        self.args.stage = "prepare"
        run_stage(ws, self.args, RunBudget(0))
        self.assertEqual(self.selected, ["train", "validation"])
        self.assertIsNone(ws._scorer)
        with self.assertRaisesRegex(RuntimeError, "prepare does not"):
            ws.scorer()

    def test_model_and_window_drift_rejected(self):
        ws = ServerWorkspace(self.args, None)
        ws.windows("train")
        path = ws.root / "windows_train.json"
        record = load_json(path)
        record["windows"][0]["tokens"][0] += 1
        save_json(path, record)
        with self.assertRaisesRegex(ValueError, "modified"):
            ws.windows("train")
        (self.args.model_dir / "model.safetensors").write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "locked"):
            ServerWorkspace(self.args, None)

    def test_7b_vocab_and_shape_validation(self):
        validate_model(MODEL_CONFIG)
        with self.assertRaises(ValueError):
            validate_model({**MODEL_CONFIG, "hidden_size": 1536})
        windows = [{"id": "train:000000:000000", "document_id": "train:000000", "start": 0,
                    "tokens": [152000] * 1024}]
        validate_windows(windows, "train", 1, 152064)
        with self.assertRaises(ValueError):
            validate_windows(windows, "train", 1, 151936)

    def test_missing_shard_and_changed_runtime_rejected(self):
        ws = ServerWorkspace(self.args, {"gpu_uuid": "GPU-fake"})
        save_json(ws.root / "environment.json", {"protocol_id": ws.protocol_id,
                                                "runtime": {"gpu_uuid": "GPU-fake"}})
        with self.assertRaisesRegex(ValueError, "GPU/software"):
            ServerWorkspace(self.args, {"gpu_uuid": "GPU-other"})
        save_json(self.args.model_dir / "model.safetensors.index.json",
                  {"weight_map": {"w": "missing-shard.safetensors"}})
        with self.assertRaisesRegex(ValueError, "missing"):
            ServerWorkspace(self.args, None)


if __name__ == "__main__":
    unittest.main()
