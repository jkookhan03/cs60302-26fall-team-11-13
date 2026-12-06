"""Atomic checkpoints tolerate brief Windows locks without hiding real errors."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.records import atomic_write


class AtomicCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.path = self.root / "checkpoint.txt"
        self.path.write_text("old", encoding="utf-8")

    def test_transient_lock_retries_replacement_without_rewriting(self):
        original_replace = Path.replace
        writes, attempts = [], []

        def replace(source, target):
            attempts.append(source)
            self.assertEqual(target.read_text(encoding="utf-8"), "old")
            if len(attempts) < 3:
                raise PermissionError("temporary scanner lock")
            return original_replace(source, target)

        def writer(handle):
            writes.append(True)
            handle.write("new")

        with patch("src.records.Path.replace", autospec=True, side_effect=replace), \
             patch("src.records.sleep") as delay:
            atomic_write(self.path, writer)
        self.assertEqual(len(writes), 1)
        self.assertEqual(delay.call_count, 2)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "new")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_permanent_lock_is_bounded_and_preserves_old_checkpoint(self):
        with patch("src.records.Path.replace", side_effect=PermissionError("locked")) as replace, \
             patch("src.records.sleep") as delay:
            with self.assertRaisesRegex(PermissionError, "locked"):
                atomic_write(self.path, lambda handle: handle.write("new"))
        self.assertEqual(replace.call_count, 6)
        self.assertEqual(delay.call_count, 5)
        self.assertLess(sum(call.args[0] for call in delay.call_args_list), 1)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "old")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_other_io_errors_are_not_retried(self):
        with patch("src.records.Path.replace", side_effect=OSError("disk failure")) as replace, \
             patch("src.records.sleep") as delay:
            with self.assertRaisesRegex(OSError, "disk failure"):
                atomic_write(self.path, lambda handle: handle.write("new"))
        self.assertEqual(replace.call_count, 1)
        delay.assert_not_called()
        self.assertEqual(self.path.read_text(encoding="utf-8"), "old")
        self.assertEqual(list(self.root.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
