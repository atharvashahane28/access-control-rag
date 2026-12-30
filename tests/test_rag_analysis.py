import unittest
import numpy as np
import pandas as pd

from src.config import load_config
from src.rag.analysis import cost_table, describe, interval, paired, summarize, validate
from src.rag.analysis_demo import simulate


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.sample = pd.read_csv(cls.cfg["paths"]["results_dir"] / "answer_sample.csv")
        cls.frame, cls.costs = simulate(cls.sample, cls.cfg)
        cls.settings = cls.cfg["answer_analysis"]
        cls.k = cls.cfg["retrieval"]["k"]

    def checked(self, f):
        return validate(f, self.sample, list(self.settings["demo"]), self.k)

    def test_contract(self):
        df = self.checked(self.frame.sample(frac=1, random_state=42))
        x = paired(df, "adjusted", self.k)
        self.assertEqual(len(x), 4200)
        self.assertTrue((x[~x.ordered_change].loss.dropna() == 0).all())
        self.assertEqual(x[x.source == "reference"].agreement.count(), 0)
        self.assertEqual(x.agreement.count(), 3600)
        self.assertTrue(x[x.adjusted_correctness.isin(["U", "ERROR"])].loss.isna().all())
        self.assertEqual(set(x.retrieval), {"full", "short", "empty"})

    def test_errors(self):
        with self.assertRaises(ValueError):
            self.checked(self.frame.iloc[:-1])
        for key, value in [("adjusted_correctness", 3), ("raw_agreement", 2),
                           ("user_id", "unknown"), ("ordered_change", True)]:
            changed = self.frame.copy()
            changed.loc[0, key] = value
            with self.assertRaises(ValueError):
                self.checked(changed)

    def test_sign_and_pairwise_missing(self):
        df = self.checked(self.frame)
        idx = df.sample_id.eq(0)
        ref = idx & df.source.eq("reference")
        df.loc[ref, "adjusted_correctness"] = 2
        df.loc[idx & ~ref, "adjusted_correctness"] = 0
        x = paired(df, "adjusted", self.k)
        self.assertTrue((x[idx & ~ref].loss == 2).all())
        df.loc[ref, "adjusted_correctness"] = "ERROR"
        self.assertTrue(paired(df, "adjusted", self.k)[idx].loss.isna().all())

    def test_user_bootstrap(self):
        g = pd.DataFrame(dict(access_level=["low"]*3, user_id=["a", "a", "b"], loss=[0., 2., 1.]))
        self.assertEqual(interval(g, self.settings, 42), (1., 1.))
        self.assertTrue(np.isnan(interval(g.iloc[:2], self.settings, 42)).all())
        g.loss = np.nan
        self.assertTrue(np.isnan(interval(g, self.settings, 42)).all())

    def test_test_contrasts(self):
        from src.rag.tradeoffs import contrasts
        df = self.checked(self.frame)
        candidates = df[df.source.ne("reference")].copy()
        candidates["adjusted_agreement"] = "2"
        out = contrasts(candidates, 42)
        self.assertEqual(len(out), 15)
        self.assertTrue(out.full_rate_diff.eq(0).all())
        candidates.iloc[0, candidates.columns.get_loc("adjusted_agreement")] = "ERROR"
        with self.assertRaises(ValueError):
            contrasts(candidates, 42)

    def test_cost_guard(self):
        x = paired(self.checked(self.frame), "adjusted", self.k)
        ungraded = cost_table(x, self.costs.assign(session="shared"), None, False)
        self.assertTrue(ungraded.within_margin.isna().all())
        table = cost_table(x, self.costs, .1, True)
        self.assertTrue(table.groupby("access_level").common_n.nunique().eq(1).all())
        self.assertTrue(table[table.source.eq("reference")].common_loss.eq(0).all())
        with self.assertRaises(ValueError):
            cost_table(x, self.costs, .1, False)
        with self.assertRaises(ValueError):
            cost_table(x, self.costs.iloc[:-1], .1, True)
