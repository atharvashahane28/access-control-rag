import json
import tempfile
import unittest
from pathlib import Path

from src.rag.pilot import read_bundle, run


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(split="dev", settings={"temperature": 0}, seed=42, cases=[
            dict(workload_id=1, variant="empty", passage_ids=[],
                 prompt='Instructions\n{"passages": {}, "question": "Q"}')])

    def test_resume_skips_model_and_keeps_provenance(self):
        raw = json.dumps(self.data).encode()
        with tempfile.TemporaryDirectory() as root:
            saved = run(raw, root, "test", lambda _: lambda prompt: {"answer": "Mock"})
            self.assertEqual(saved[0]["case"], self.data["cases"][0])
            self.assertEqual(run(raw, root, "test", self.fail), saved)
            next(Path(root).rglob("*.json")).write_text("{}")
            with self.assertRaises(ValueError):
                run(raw, root, "test", self.fail)

    def test_reject_test_data(self):
        self.data["split"] = "test"
        with self.assertRaises(ValueError):
            read_bundle(json.dumps(self.data))

    def test_reject_unaligned_ids(self):
        self.data["cases"][0]["passage_ids"] = ["extra"]
        with self.assertRaises(ValueError):
            read_bundle(json.dumps(self.data))
