"""In-search filtering tests on small made-up data; no checkpoint needed."""
import gc
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd

from src.config import load_config
from src.in_search import (evaluate_quality, measure_requests, permission_filter, report,
                           search_user, sweep)
from src.organization import build_workload, file_hash
from src.per_role import benchmark_dir, configurations
from src.postfilter import benchmark_dir as postfilter_dir, checked_manifest, manifest
from src.postfilter_benchmark import (build_hnsw, evaluate_quality as evaluate_postfilter,
                                      measure_requests as measure_postfilter)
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


class SmallWorkload(unittest.TestCase):
    """Three users, 12 questions and 300 passages in 5 departments."""
    def setUp(self):
        self.cfg = load_config()
        self.k, self.seed = self.cfg["retrieval"]["k"], self.cfg["seed"]
        rng = np.random.default_rng(1)
        self.vectors, self.queries = normalized(rng.normal(size=(300, 8))), normalized(rng.normal(size=(12, 8)))
        self.departments = np.arange(300) % 5
        self.passage_ids = [f"p{row}" for row in range(300)]
        self.question_ids = [f"q{row}" for row in range(12)]
        users = self.users = [{"user_id": level, "access_level": level, "home_department": 0, "department_ids": granted}
                              for level, granted in (("low", [0]), ("medium", [0, 1]), ("high", [0, 1, 2, 3]))]
        # Question i is answered by passage i and by one passage every user may see.
        labels = {f"q{i}": sorted({i, 5 * i}) for i in range(12)}
        qrels = pd.DataFrame([{"question_id": qid, "passage_id": f"p{row}"}
                              for qid, rows in labels.items() for row in rows])
        self.relevant = {qid: [(f"p{row}", row) for row in rows] for qid, rows in labels.items()}
        self.workload = build_workload(self.passage_ids, self.question_ids, self.departments, qrels, users)
        self.masks = {u["user_id"]: np.isin(self.departments, u["department_ids"]) for u in users}
        self.reference = np.array([exact_permitted_search(
            self.vectors, self.queries[[int(pair.question_id[1:])]],
            np.flatnonzero(self.masks[pair.user_id]), self.k)[0][0] for pair in self.workload.itertuples()])
        self.index, _ = build_hnsw(self.vectors, self.cfg["postfilter"], self.seed)
        self.configuration = configurations(self.cfg, "in_search")[-1]
        self.postfilter = {"candidate_count": 25, "ef_search": 128}


class MeasurementTests(SmallWorkload):
    def evaluate(self):
        return evaluate_quality(self.index, self.queries, self.question_ids, self.workload, self.reference,
                                self.passage_ids, self.masks, self.relevant, self.configuration, self.k)

    def measure(self):
        return measure_requests(self.index, self.queries, self.question_ids, self.workload, self.masks,
                                self.cfg["postfilter"], self.seed, self.k, self.configuration)

    def test_accuracy_matches_single_requests_and_the_exact_reference(self):
        rows, scores, metrics = self.evaluate()
        self.assertTrue((metrics.exact_overlap == 1).all())  # effort is above the corpus size
        self.assertEqual(metrics.workload_id.tolist(), self.workload.workload_id.tolist())
        for pair in self.workload.itertuples():
            single, single_scores = search_user(
                self.index, self.queries[int(pair.question_id[1:])],
                permission_filter(self.masks[pair.user_id]), self.k, self.configuration)
            self.assertEqual(rows[pair.workload_id].tolist(), single.tolist())
            np.testing.assert_allclose(scores[pair.workload_id], single_scores, rtol=1e-5)

    def test_same_tables_as_postfiltering(self):
        _, _, metrics = evaluate_postfilter(
            self.index, self.queries, self.question_ids, self.workload, self.reference, self.passage_ids,
            self.masks, self.relevant, self.postfilter, self.k)
        self.assertEqual(self.evaluate()[2].columns.tolist(), metrics.columns.tolist())
        expected, _ = measure_postfilter(
            self.index, self.vectors, self.queries, self.question_ids, self.workload, self.masks,
            self.cfg["postfilter"], self.seed, self.k, self.postfilter)
        timings, keys = self.measure(), ["workload_id", "repeat"]
        self.assertEqual(timings.columns.tolist(), expected.columns.tolist())
        self.assertEqual(timings[keys].values.tolist(), expected[keys].values.tolist())
        self.assertTrue((timings.latency_ms > 0).all())
        self.assertTrue((timings.distance_computations > 0).all())

    def test_forbidden_results_stop_both_measurements(self):
        everything = permission_filter(np.ones(300, dtype=bool))
        with patch("src.in_search.permission_filter", return_value=everything):  # a broken filter
            with self.assertRaisesRegex(ValueError, "Unauthorized"):
                self.evaluate()
            with self.assertRaisesRegex(ValueError, "Unauthorized"):
                self.measure()


class StageTests(SmallWorkload):
    """Run the stages in a temporary data folder; the project's own data is never touched."""
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cfg["paths"]["data_dir"] = Path(temporary.name)
        self.results = self.cfg["paths"]["results_dir"] = Path(temporary.name) / "results"
        self.root, signature = benchmark_dir(self.cfg, "in_search"), {"protected_hashes": {}}
        for name in ("prepared", "shared"):
            (postfilter_dir(self.cfg) / name).mkdir(parents=True)
        (postfilter_dir(self.cfg) / "prepared" / "meta.json").write_text("{}")
        self.shared = postfilter_dir(self.cfg) / "shared"
        faiss.write_index(self.index, str(self.shared / "shared.faiss"))
        manifest(self.shared, signature, ["shared.faiss"])
        organization = {"users": self.users, "departments": pd.DataFrame(
            {"passage_id": self.passage_ids, "department_id": self.departments})}
        context = {"emb": {"passage_ids": self.passage_ids}, "org": organization, "workload": self.workload,
                   "vectors": self.queries, "ids": self.question_ids, "reference_rows": self.reference,
                   "relevant": self.relevant, "sample": self.workload, "masks": self.masks}
        for name, value in (("src.per_role.load_context", context), ("builtins.print", None),
                            ("src.per_role.postfilter_signature", signature),
                            ("src.in_search.load_organization", organization)):
            patcher = patch(name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_dev_must_run_before_test_and_results_are_protected(self):
        with self.assertRaisesRegex(ValueError, "--stage dev first"):
            sweep(self.cfg, "test")
        sweep(self.cfg, "dev")
        sweep(self.cfg, "test")
        with self.assertRaisesRegex(ValueError, "already exist"):
            sweep(self.cfg, "test")
        with np.load(self.root / "test" / "ef512" / "topk.npz") as saved:
            self.assertEqual(set(saved.files), {"passage_rows", "scores", "workload_ids"})
            for wid, rows in zip(saved["workload_ids"], saved["passage_rows"]):
                self.assertTrue(self.masks[self.workload.user_id[wid]][rows[rows >= 0]].all())

    def test_changed_shared_index_is_refused(self):
        with open(self.shared / "shared.faiss", "ab") as handle:
            handle.write(b"x")
        with self.assertRaisesRegex(ValueError, "Changed or missing"):
            sweep(self.cfg, "dev")
        self.assertFalse((self.root / "dev").exists())

    def test_report_matches_saved_results(self):
        sweep(self.cfg, "dev")
        per_role = benchmark_dir(self.cfg)
        for name in ("indexes", "memory"):
            (per_role / name).mkdir(parents=True)
        (per_role / "indexes" / "meta.json").write_text("{}")
        manifest(per_role / "memory", {"shared_meta_sha256": file_hash(self.shared / "meta.json"),
                                       "indexes_meta_sha256": file_hash(per_role / "indexes" / "meta.json")},
                 [], shared_index={"n_passages": 300, "ram_bytes": 2**20, "serialized_bytes": 2**20})
        report(self.cfg)
        text = (self.results / "in_search_dev.md").read_text()
        self.assertIn("# In-search filtering: dev", text)
        self.assertIn("permission filter of 38 bytes", text)  # 300 passages, one bit each
        self.assertTrue((self.results / "in_search_dev_overlap_latency.png").exists())
        self.assertFalse((self.results / "in_search_test.md").exists())
        table = pd.read_csv(self.results / "in_search_dev_summary.csv")
        low = pd.read_csv(self.root / "dev" / "ef32" / "metrics.csv").query("access_level == 'low'")
        row = table[(table["name"] == "ef32") & (table.access_level == "low")].iloc[0]
        self.assertAlmostEqual(row.exact_overlap, low.exact_overlap.mean())


if __name__ == "__main__":
    unittest.main()
