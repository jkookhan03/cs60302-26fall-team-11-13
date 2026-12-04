"""Verify that the published notebooks embed the tracked Python source."""

import json
from pathlib import Path
import unittest

from build_notebooks import OUTPUT, all_notebooks


class NotebookArtifactTest(unittest.TestCase):
    def test_artifact_source_embedding(self):
        notebooks = list(all_notebooks())
        self.assertEqual(len(notebooks), 7)
        root = Path(__file__).resolve().parents[1]
        for filename, notebook in notebooks:
            self.assertEqual(notebook, json.loads((OUTPUT / filename).read_text(encoding="utf-8")))
            self.assertEqual(notebook["metadata"]["accelerator"], "GPU")
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                if code.startswith("%%writefile"):
                    line, code = code.split("\n", 1)
                    name = line.rsplit("/", 1)[1]
                    self.assertEqual(code, (root / "src" / name).read_text(encoding="utf-8"))
                compile(code, filename, "exec")
