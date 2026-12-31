import unittest

import numpy as np
import pandas as pd

from src.rag.paper_analysis import contrasts, full_interval


class SectionSix(unittest.TestCase):
    def test_user_resampling_and_level_weights(self):
        # One user per level. Every resample must retain their original weights.
        frame = pd.DataFrame(
            {
                "access_level": ["low", "low", "high"],
                "user_id": [1, 1, 2],
                "full": [True, True, False],
            }
        )
        interval = full_interval(frame, np.random.default_rng(42), 100, 0.05)
        np.testing.assert_allclose(interval, [2 / 3] * 3)

    def test_gap_ignores_recall_gains(self):
        frame = pd.DataFrame(
            {
                "access_level": ["low"] * 3,
                "user_id": [1] * 3,
                "source": ["a"] * 3,
                "label_delta": [-1, 0, 1],
                "miss": [1.0, 0.0, 1.0],
            }
        )
        (row,) = contrasts(frame, "changed", 42, 100, 0.05)
        self.assertEqual(row[2:5], [1.0, 1.0, 1.0])
        self.assertTrue(np.isnan(row[5]))
