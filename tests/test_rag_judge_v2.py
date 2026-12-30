import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.config import REPO_ROOT
from src.rag.judge_v2 import controls_and_key, evaluate, pack, parse, prepare, request, run, summary


class JudgeV2Tests(unittest.TestCase):
    def setUp(self):
        groups = json.loads((REPO_ROOT / "results/judge_controls.json").read_bytes())
        self.cases, self.key = controls_and_key(groups)
        rubric = (REPO_ROOT / "results/judge_rubric_v2.md").read_text(encoding="utf8")
        self.jobs, self.links = prepare(self.cases, rubric, 42)

    def test_blinding(self):
        for job in self.jobs:
            self.assertNotIn("expected", job["data"])
            if job["metric"] == "sufficiency":
                self.assertEqual(set(job["data"]), {"question", "evidence"})
            if job["metric"] == "agreement":
                self.assertEqual(set(job["data"]), {"A", "B", "question"})
        self.assertEqual(self.links["partial"]["sufficiency"], self.links["unsupported"]["sufficiency"])
        self.assertEqual(len(self.cases), 13)

    def test_rule_overrides_and_errors(self):
        rows = [dict(result=dict(score=1), error=None) for _ in self.jobs]
        rows[self.links["justified_refusal"]["agreement"]] = dict(result=None, error="invalid")
        rows[self.links["unanswerable"]["sufficiency"]]["result"]["score"] = 0
        results = evaluate(self.cases, self.links, rows)
        reports = {r["name"]:r for r in results}
        r = reports["justified_refusal"]
        self.assertEqual(r["raw"]["agreement"], "ERROR")
        self.assertEqual(r["adjusted"]["agreement"], 0)
        self.assertEqual(r["adjusted"]["grounding"], 2)
        self.assertEqual(r["adjusted"]["correctness"], 0)
        self.assertEqual(reports["unsupported"]["adjusted"]["grounding"], 0)
        self.assertIsNone(reports["unanswerable"]["adjusted"]["correctness"])
        self.assertIn("review refusal", reports["explained_refusal"]["notes"])
        self.assertGreater(summary(results, self.key)["raw"]["agreement"]["errors"], 0)

    def test_invalid_output(self):
        job = self.jobs[0]
        for score, ids in [(True, ["G1"]), (1, []), (1, ["A"]), (2, ["G1"]), (None, [])]:
            with self.assertRaises(ValueError):
                parse(pack(dict(score=score, reason="fake", evidence_ids=ids)).decode(), job)

    def test_resume_and_integrity(self):
        def fake(cfg):
            return lambda text: dict(raw="bad", truncated=False)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path, rows = run(self.jobs, {}, temp, "mock", factory=fake)
            self.assertTrue(all(row["error"] for row in rows))
            self.assertEqual(run(self.jobs, {}, temp, "mock", factory=self.fail)[1], rows)
            (path / "0.json").write_bytes(b"{}")
            with self.assertRaises((KeyError, ValueError)):
                run(self.jobs, {}, temp, "mock", review=True)
