import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from math_posttraining.integrity import verify_input_spec


class FrozenInputIntegrityTest(unittest.TestCase):
    def test_verifies_bytes_and_json_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ids.json"
            payload = json.dumps(["a", "b"]).encode()
            path.write_bytes(payload)
            result = verify_input_spec(
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "json_array_count": 2,
                }
            )
            self.assertEqual(result["json_array_count"], 2)

    def test_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text("changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_input_spec({"path": str(path), "sha256": "0" * 64})
