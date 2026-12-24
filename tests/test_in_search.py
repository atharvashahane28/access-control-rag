"""In-search filtering tests on small made-up data; no checkpoint needed."""
import gc
import unittest

import faiss
import numpy as np

from src.config import load_config
from src.in_search import permission_filter, search_user
from src.postfilter_benchmark import build_hnsw
from src.reference import exact_permitted_search


def normalized(vectors):
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class SearchTests(unittest.TestCase):
    """1,003 passages in 5 departments, so the last byte of the filter is only partly used."""
    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        cls.k, cls.efforts = cfg["retrieval"]["k"], cfg["in_search"]["ef_search_values"]
        rng = np.random.default_rng(42)
        cls.departments = np.arange(1003) % 5
        cls.vectors = normalized(rng.normal(size=(1003, 16)))
        cls.queries = normalized(rng.normal(size=(30, 16)))
        cls.index, _ = build_hnsw(cls.vectors, cfg["postfilter"], cfg["seed"])

    def search(self, query, allowed, effort):
        return search_user(self.index, query, permission_filter(allowed), self.k, {"ef_search": effort})

    def test_no_forbidden_or_duplicate_passages_at_any_effort(self):
        for departments in ([0], [1, 3], [0, 1, 2, 4]):
            allowed = np.isin(self.departments, departments)
            for effort in self.efforts:
                for query in self.queries:
                    rows, _ = self.search(query, allowed, effort)
                    found = rows[rows >= 0]
                    self.assertTrue(allowed[found].all())
                    self.assertEqual(len(set(found.tolist())), len(found))

    def test_very_high_effort_matches_exact_search(self):
        for departments in ([0], [1, 3], [0, 1, 2, 4]):
            allowed = np.isin(self.departments, departments)
            expected, expected_scores, _, _ = exact_permitted_search(
                self.vectors, self.queries, np.flatnonzero(allowed), self.k)
            for position, query in enumerate(self.queries):
                rows, scores = self.search(query, allowed, len(self.vectors))
                self.assertEqual(rows.tolist(), expected[position].tolist())
                np.testing.assert_allclose(scores, expected_scores[position], rtol=1e-5)

    def test_search_walks_through_forbidden_passages(self):
        """Guards the FAISS behaviour described in src/in_search.py."""
        for target in range(0, 1003, 50):
            allowed = np.zeros(1003, dtype=bool)
            allowed[target] = True  # every other passage on the way is forbidden
            rows, scores = self.search(self.vectors[target], allowed, max(self.efforts))
            self.assertEqual(rows.tolist(), [target] + [-1] * (self.k - 1))
            self.assertTrue(np.isneginf(scores[1:]).all())

    def test_filter_does_not_change_the_search_work(self):
        def distances(allowed):
            faiss.cvar.hnsw_stats.reset()
            self.search(self.queries[0], allowed, min(self.efforts))
            return faiss.cvar.hnsw_stats.ndis
        everything = distances(np.ones(1003, dtype=bool))
        self.assertGreater(everything, 0)
        self.assertEqual(distances(self.departments == 0), everything)

    def test_filter_keeps_its_own_permissions_in_memory(self):
        allowed = self.departments == 2
        user_filter = permission_filter(allowed)
        gc.collect()
        self.assertEqual([user_filter.is_member(row) for row in range(1003)], allowed.tolist())

    def test_user_without_passages_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no permitted"):
            permission_filter(np.zeros(10, dtype=bool))


if __name__ == "__main__":
    unittest.main()
