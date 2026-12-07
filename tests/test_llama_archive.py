"""Exercise archived-result verification without loading any model or GPU."""

import csv
import hashlib
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_llama_results.py"
ARCHIVE = ROOT / "docs" / "assets" / "llama32-1b"


class LlamaArchiveTest(unittest.TestCase):
    def verify(self, *arguments):
        return subprocess.run(
            [sys.executable, "-O", str(SCRIPT), *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_committed_archive_reproduces_results_and_measured_source(self):
        result = self.verify("--check-source", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["status"], "pass")
        self.assertTrue(summary["source_matches"])
        self.assertTrue(summary["c_excluded"])
        self.assertEqual(summary["raw_scores"]["test_windows"], 192)
        self.assertEqual(summary["raw_scores"]["run09_windows"], 128)

    def test_modified_export_fails_checksum_check(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "archive"
            copytree(ARCHIVE, archive)
            path = archive / "run-ab" / "test-document-scores.csv"
            # Same byte length, so this specifically exercises the content hash.
            content = path.read_bytes()
            path.write_bytes(content.replace(b"1473.806", b"1474.806", 1))
            result = self.verify("--archive", str(archive))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Checksum mismatch", result.stderr)

    def test_changed_raw_loss_is_detected_even_with_updated_file_checksum(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "archive"
            copytree(ARCHIVE, archive)
            path = archive / "run-ab" / "test-document-scores.csv"
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                fields, records = reader.fieldnames, list(reader)
            records[0]["nll_sum"] = str(float(records[0]["nll_sum"]) + 1)
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
            inventory_path = archive / "files.json"
            inventory = json.loads(inventory_path.read_text())
            for entry in inventory["files"]:
                if entry["path"] == "run-ab/test-document-scores.csv":
                    entry["bytes"] = path.stat().st_size
                    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            inventory_path.write_text(json.dumps(inventory))
            result = self.verify("--archive", str(archive))
        self.assertEqual(result.returncode, 1)
        self.assertIn("test mean fp16", result.stderr)


if __name__ == "__main__":
    unittest.main()
