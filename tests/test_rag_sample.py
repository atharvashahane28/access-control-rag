import json
import unittest

import pandas as pd

from src.config import REPO_ROOT
from src.rag.sample import draw
from src.rag import validation


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.quotas = {"low": {"in_department": 2}, "high": {"mixed": 1}}
        self.w = pd.DataFrame([
            (20, "a", "h", "high", "mixed"), (21, "a", "l", "low", "in_department"),
            (13, "b", "l", "low", "in_department"), (15, "b", "m", "low", "in_department"),
            (14, "c", "l", "low", "in_department")],
            columns=["workload_id", "question_id", "user_id", "access_level", "question_type"])

    def test_frozen_extension(self):
        from src.config import load_config
        from hashlib import sha256

        original = (REPO_ROOT / "results/answer_sample_300.csv").read_bytes()
        self.assertEqual(sha256(original).hexdigest(), "87a5195b96b96ad727337fd58f72bca5a2827bd7e0ada752f59c900c52058f7e")
        path = REPO_ROOT / "results/answer_sample.csv"
        self.assertTrue(path.read_bytes().startswith(original))
        rows = pd.read_csv(path)
        self.assertEqual(rows.sample_id.tolist(), list(range(600)))
        self.assertTrue(rows.question_id.is_unique and rows.workload_id.is_unique)
        self.assertEqual(rows.user_id.nunique(), 93)
        counts = rows.groupby(["access_level", "question_type"]).size().to_dict()
        quotas = load_config()["answer_sampling"]["quotas"]
        self.assertEqual(counts, {(a, t): n for a, types in quotas.items() for t, n in types.items()})

    def test_distinct_and_reproducible(self):
        sample = draw(self.w, self.quotas, 42)
        pd.testing.assert_frame_equal(sample, draw(self.w.iloc[::-1], self.quotas, 42))
        self.assertEqual(sample.sample_id.tolist(), [0, 1, 2])
        self.assertEqual(sample.question_id.nunique(), 3)
        self.assertIn(20, sample.workload_id.tolist())
        self.assertNotIn(21, sample.workload_id.tolist())

    def test_reject_impossible_quota(self):
        self.quotas["low"]["in_department"] = 3
        with self.assertRaises(ValueError):
            draw(self.w, self.quotas, 42)

    def test_notebook_validator_matches_module(self):
        nb = json.loads((REPO_ROOT / "notebooks/09_generation_pilot.ipynb").read_bytes())
        source = "".join(nb["cells"][-1]["source"])
        import inspect
        self.assertIn(inspect.getsource(validation).strip(), source)
