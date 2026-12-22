"""Per-role index tests on small made-up data; no checkpoint needed."""
import unittest

import numpy as np

from src.config import load_config
from src.per_role import build_role_index, role_passage_rows


def small_corpus():
    """60 normalized passages spread over 3 departments."""
    vectors = np.random.default_rng(42).normal(size=(60, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, np.arange(60) % 3


class BuildTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.settings, self.seed = cfg["per_role"], cfg["seed"]
        self.vectors, self.departments = small_corpus()
        self.role = {"role_id": "medium_00", "department_ids": [0, 2]}

    def build(self):
        return build_role_index(self.vectors, self.departments, self.role, self.settings, self.seed)

    def test_index_holds_exactly_the_permitted_passages(self):
        built = self.build()
        expected = [row for row in range(60) if self.departments[row] in (0, 2)]
        self.assertEqual(built["rows"].tolist(), expected)
        self.assertEqual(built["index"].ntotal, len(expected))
        stored = built["index"].reconstruct_n(0, built["index"].ntotal)
        np.testing.assert_array_equal(stored, self.vectors[expected])

    def test_same_seed_gives_the_same_index(self):
        first, second = self.build()["index"], self.build()["index"]
        results = [index.search(self.vectors[:5], 5) for index in (first, second)]
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])

    def test_empty_role_and_misaligned_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no passages"):
            role_passage_rows(self.departments, {"role_id": "low_09", "department_ids": [9]})
        with self.assertRaisesRegex(ValueError, "do not align"):
            build_role_index(self.vectors[:-1], self.departments, self.role, self.settings, self.seed)

    def test_build_settings_match_the_shared_index(self):
        cfg = load_config()
        for name in ("hnsw_m", "ef_construction", "n_threads"):
            self.assertEqual(cfg["per_role"][name], cfg["postfilter"][name])


if __name__ == "__main__":
    unittest.main()
