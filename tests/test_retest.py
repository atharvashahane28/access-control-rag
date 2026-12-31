import tempfile
import unittest
from pathlib import Path
from src.rag.retest import correctness_attempt, evaluate_retest, retest
from src.rag.build_retest import notebook


class Retest(unittest.TestCase):
    job = dict(metric="correctness", rule="old", data={"evidence":{"G1":"sample"}})
    good = dict(raw='{"score":1,"reason":"partial","evidence_ids":["G1"]}', truncated=False)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ([self.job, {"metric":"agreement"}], [{}, {"unchanged":True}], {}, Path(tmp), "test")
            answers = iter([dict(raw="{",truncated=False), self.good])
            folder, rows = retest(*args, factory=lambda cfg: lambda prompt: next(answers))
            self.assertEqual(len(rows[0]["attempts"]), 2)
            self.assertEqual(rows[0]["result"]["score"], 1)
            self.assertTrue(rows[1]["unchanged"])
            self.assertEqual(retest(*args, review=True)[1], rows)
            (folder/"0.json").write_text("{}")
            with self.assertRaises((KeyError, ValueError)):
                retest(*args, review=True)

    def test_fail_closed(self):
        for response in [dict(self.good, truncated=True),dict(self.good,raw=self.good["raw"].replace('"G1"', ''))]:
            item = correctness_attempt(self.job, lambda prompt: response)
            self.assertEqual(len(item["attempts"]), 2)
            self.assertTrue(item["error"])
            self.assertIsNone(item["result"])

    def test_conflict(self):
        rows = [dict(error=None, result=dict(score=x)) for x in [0,1,2]]
        result = evaluate_retest([dict(name="a",answer="text",retrieved=["x"])],
            {"a": dict(sufficiency=0,correctness=1,grounding=2)}, rows)[0]
        self.assertEqual(result["adjusted"]["correctness"], 1)
        self.assertIn("review evidence conflict or error", result["notes"])

    def test_bare_refusal(self):
        for answer, score, expected in [
            (" Insufficient evidence. ", 2, 0), ("INSUFFICIENT EVIDENCE.", 1, 0),
            ("Insufficient evidence.", None, None), ("Insufficient evidence.", 0, 0),
            ("Insufficient evidence. Here is why.", 1, 1),
        ]:
            rows = [dict(error=None, result=dict(score=x)) for x in [1, score, 2]]
            result = evaluate_retest([dict(name="a", answer=answer, retrieved=["x"])],
                {"a": dict(sufficiency=0, correctness=1, grounding=2)}, rows)[0]
            self.assertEqual(result["raw"]["correctness"], score)
            self.assertEqual(result["adjusted"]["correctness"], expected)
            self.assertEqual("correctness" in result["changed"], score != expected)

    @unittest.skipUnless(Path("data/rag/calibration/inputs.json").is_file(),
                         "private development calibration inputs unavailable")
    def test_notebook(self):
        for cell in notebook()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(s for s in cell["source"] if not s.startswith("%")), "cell", "exec")
