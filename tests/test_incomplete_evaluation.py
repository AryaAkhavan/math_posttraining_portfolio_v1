import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate import write_incomplete_evaluation


class IncompleteEvaluationTest(unittest.TestCase):
    def test_partial_records_are_preserved_without_complete_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            rows = [
                {
                    "id": "a",
                    "completion_index": 0,
                    "technical_failure": None,
                }
            ]
            write_incomplete_evaluation(
                output_dir=output_dir,
                rows=rows,
                fixed_ids=["a", "b"],
                reason="deadline",
            )

            incomplete = json.loads(
                (output_dir / "INCOMPLETE.json").read_text(encoding="utf-8")
            )
            self.assertEqual(incomplete["completed_example_ids"], 1)
            self.assertEqual(incomplete["missing_ids"], ["b"])
            self.assertFalse((output_dir / "summary.json").exists())
