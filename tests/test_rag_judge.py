import json
import tempfile
import unittest
from pathlib import Path

from src.config import REPO_ROOT
from src.rag.judge import digest, pack, parse, prompt, run_jobs, tasks


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bundle = dict(split="dev", seed=42, judge={}, gold={"1": {"a": "gold only"}}, files={})
        for variant in ["reference", "empty"]:
            case = dict(workload_id=1, user_id="hidden_user", question_id="hidden_q", variant=variant,
                        prompt=json.dumps(dict(question="Question", passages={} if variant == "empty"
                                               else {"1": "retrieved only"})))
            raw = pack(dict(case=case, answer="Yes [1]" if variant == "reference" else "Insufficient evidence."))
            path = self.root / (variant + ".json")
            path = path.with_name("1_" + path.name)
            path.write_bytes(raw)
            self.bundle["files"][path.name] = digest(raw)
        self.rubric = (REPO_ROOT / "results/judge_rubric.md").read_text(encoding="utf8")
        self.jobs = list(tasks(self.bundle, self.root, self.rubric))

    def test_blinding_and_order(self):
        self.assertEqual(len(self.jobs), 6)
        for job in self.jobs:
            text = prompt(job)
            self.assertNotIn("hidden_user", text)
            self.assertNotIn("hidden_q", text)
            self.assertEqual("gold only" in text, job["metric"] == "correctness")
            if job["metric"] != "grounding":
                self.assertNotIn("retrieved only", text)
        a, b = [j["data"] for j in self.jobs if j["metric"] == "agreement"]
        self.assertEqual((a["A"], a["B"]), (b["B"], b["A"]))
        self.assertNotIn("[1]", a["A"] + a["B"])

    def test_invalid_scores_and_label_ids(self):
        job = self.jobs[0]
        for score, ids in [(True, ["G1"]), (3, ["G1"]), (1, []), (2, ["G2"]), (0, ["R1"])]:
            with self.assertRaises(ValueError):
                parse(json.dumps(dict(score=score, reason="x", evidence_ids=ids)), job)
        unknown = json.dumps(dict(score=None, reason="ambiguous", evidence_ids=[]))
        self.assertIsNone(parse(unknown, job)["score"])
        with self.assertRaises(ValueError):
            parse(unknown, self.jobs[1])

    def test_error_preserved_and_no_gpu_on_review(self):
        fake = lambda _: lambda text: dict(raw="not JSON", truncated=False)
        folder, rows = run_jobs(self.jobs, self.bundle, self.root, "fixture", factory=fake)
        self.assertTrue(all(r["error"] and r["result"] is None for r in rows))
        self.assertEqual(rows, run_jobs(self.jobs, self.bundle, self.root, "fixture",
                                       review=True, factory=self.fail)[1])
        (folder / "judgments.jsonl").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run_jobs(self.jobs, self.bundle, self.root, "fixture", review=True)

    def test_modified_source_refused(self):
        (self.root / "1_empty.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            list(tasks(self.bundle, self.root, self.rubric))
