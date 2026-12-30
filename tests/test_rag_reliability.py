import unittest
import numpy as np
import pandas as pd
from src.rag.reliability import kappa, contrasts
from src.rag.analysis import paired, describe
from src.rag.analysis_demo import simulate
from src.config import load_config


class ReliabilityTests(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(kappa(np.eye(3)), 1)
        self.assertAlmostEqual(kappa(np.ones((2, 2))), 0)
        self.assertAlmostEqual(kappa(np.array([[0,1],[1,0]])), -1)
        self.assertTrue(np.isnan(kappa(np.array([[2,0],[0,0]]))))
        m = np.array([[2,1,0],[1,2,0],[0,0,2]])
        self.assertGreater(kappa(m,True), kappa(m))

    def test_contrast_pairing(self):
        rows = [dict(sample_id=i,user_id=i,access_level="low",source=s,loss=j-1)
                for i in range(5) for j,s in enumerate("abc")]
        points = [dict(kind="lossy",name=s) for s in "abc"]
        out = contrasts(pd.DataFrame(rows[::-1]),points,dict(confidence=.95,bootstrap_draws=10),42)
        self.assertEqual(list(out.delta),[-1,-2,-1])
        self.assertTrue((out.lo==out.hi).all())

    def test_cap_follows_reference(self):
        cfg = load_config()
        sample = pd.read_csv(cfg["paths"]["results_dir"]/"answer_sample.csv").iloc[:5]
        df, _ = simulate(sample,cfg)
        df.loc[df.source.eq("reference") & df.sample_id.eq(0),"generation_flags"]="possible_truncation|other"
        x = paired(df,"raw",5)
        self.assertEqual(x.either_capped.sum(),7)
        g = x[x.source!="reference"]
        stats = describe(g,cfg["answer_analysis"],42)
        self.assertEqual(stats["capped_pairs"],6)
        self.assertAlmostEqual(stats["abstention_delta"]*len(g),stats["new_abstentions"]-stats["new_answers"])
