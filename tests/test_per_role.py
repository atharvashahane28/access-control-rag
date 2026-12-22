"""Per-role index tests on small made-up data; no checkpoint needed."""
import unittest

import numpy as np

from src.config import load_config
from src.per_role import build_role_index, merge_results, role_passage_rows, search_user
from src.reference import exact_permitted_search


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


class MergeTests(unittest.TestCase):
    def test_duplicates_are_kept_once_and_best_scores_win(self):
        first = (np.array([7, 3]), np.array([.9, .5], dtype=np.float32))
        second = (np.array([7, 4]), np.array([.9, .8], dtype=np.float32))
        rows, scores = merge_results([first, second], 2)
        self.assertEqual(rows.tolist(), [7, 4])
        np.testing.assert_allclose(scores, [.9, .8])

    def test_short_results_are_padded(self):
        rows, scores = merge_results([(np.array([2]), np.array([.4], dtype=np.float32))], 3)
        self.assertEqual(rows.tolist(), [2, -1, -1])
        self.assertTrue(np.isneginf(scores[1:]).all())


class SearchTests(unittest.TestCase):
    """Two overlapping roles: departments {0, 1} and {1}. Department 2 is forbidden to both."""
    def setUp(self):
        cfg = load_config()
        self.k, settings = cfg["retrieval"]["k"], cfg["per_role"]
        self.efforts = settings["ef_search_values"]
        self.vectors, self.departments = small_corpus()
        self.queries = np.random.default_rng(7).normal(size=(40, 8)).astype(np.float32)
        roles = [{"role_id": "medium_00", "department_ids": [0, 1]},
                 {"role_id": "low_01", "department_ids": [1]},
                 {"role_id": "low_02", "department_ids": [2]}]
        self.indexes = {role["role_id"]: build_role_index(
            self.vectors, self.departments, role, settings, cfg["seed"]) for role in roles}
        self.users = [({"role_ids": ["low_01"]}, {1}),
                      ({"role_ids": ["medium_00", "low_01"]}, {0, 1}),
                      ({"role_ids": ["medium_00", "low_02"]}, {0, 1, 2})]

    def test_no_forbidden_or_duplicate_passages_at_any_effort(self):
        for user, allowed in self.users:
            for effort in self.efforts:
                for query in self.queries:
                    rows, _ = search_user(self.indexes, user, query, self.k, {"ef_search": effort})
                    self.assertEqual(len(set(rows.tolist())), self.k)
                    self.assertTrue(set(self.departments[rows].tolist()) <= allowed)

    def test_high_effort_matches_exact_search(self):
        for user, allowed in self.users:
            permitted = np.flatnonzero(np.isin(self.departments, list(allowed)))
            expected, expected_scores, _, _ = exact_permitted_search(
                self.vectors, self.queries, permitted, self.k)
            for position, query in enumerate(self.queries):
                rows, scores = search_user(
                    self.indexes, user, query, self.k, {"ef_search": max(self.efforts)})
                self.assertEqual(rows.tolist(), expected[position].tolist())
                np.testing.assert_allclose(scores, expected_scores[position], rtol=1e-5)

    def test_role_smaller_than_k_returns_a_short_result(self):
        cfg = load_config()
        departments = np.array([0, 0] + [1] * 58)
        built = build_role_index(self.vectors, departments, {"role_id": "low_00", "department_ids": [0]},
                                 cfg["per_role"], cfg["seed"])
        rows, scores = search_user({"low_00": built}, {"role_ids": ["low_00"]}, self.queries[0],
                                   self.k, {"ef_search": min(self.efforts)})
        self.assertEqual(set(rows[:2].tolist()), {0, 1})
        self.assertEqual(rows[2:].tolist(), [-1] * (self.k - 2))
        self.assertTrue(np.isneginf(scores[2:]).all())


if __name__ == "__main__":
    unittest.main()
