"""Adversarial and miniature integration tests; no model download or large data needed."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import faiss
import numpy as np
import pandas as pd

from src.config import load_config
from src.organization import build_workload
from src.postfilter import (benchmark_dir, checked_manifest, dev_inputs, manifest,
                            prepare, protected_hashes, require_selection, run, sweep, writable)
from src.postfilter_benchmark import (build_hnsw, configurations, evaluate_quality,
                                      exact_overlap, filter_candidates, measure_requests,
                                      sample_timing_pairs, select_configuration, timing_schedule)


class FilteringTests(unittest.TestCase):
    def test_forbidden_nearest_no_refill_and_padding(self):
        rows, scores = filter_candidates(np.array([0, 1, 2]), np.array([1., .9, .8]),
                                         np.array([False, True, False, True]), 3)
        np.testing.assert_array_equal(rows, [1, -1, -1])
        self.assertAlmostEqual(scores[0], .9)
        self.assertTrue(np.isneginf(scores[1:]).all())
        self.assertNotIn(3, rows)  # permitted corpus row 3 was not a candidate

    def test_all_authorized_all_forbidden_duplicates_and_sentinel(self):
        candidates = np.array([2, 2, 1, -1, 0])
        scores = np.array([1., 1., .9, -np.inf, .8])
        rows, _ = filter_candidates(candidates, scores, np.ones(3, dtype=bool), 3)
        np.testing.assert_array_equal(rows, [2, 1, 0])
        rows, scores = filter_candidates(candidates, scores, np.zeros(3, dtype=bool), 3)
        self.assertTrue(np.all(rows == -1))
        self.assertTrue(np.isneginf(scores).all())
        empty, _ = filter_candidates(np.array([], dtype=int), np.array([]), np.ones(3, dtype=bool), 2)
        np.testing.assert_array_equal(empty, [-1, -1])

    def test_invalid_rows_scores_and_shapes_fail(self):
        for rows, scores in (([-2], [1.]), ([3], [1.]), ([0], [np.nan]), ([0], [])):
            with self.assertRaises(ValueError):
                filter_candidates(np.array(rows), np.array(scores), np.ones(3, dtype=bool), 2)

    def test_independent_exact_fixture_and_multi_role_union(self):
        passages = np.array([[1., 0.], [.8, .6], [0., 1.], [-1., 0.]], dtype=np.float32)
        query = np.array([1., 0.], dtype=np.float32)
        candidates = np.argsort(-(passages @ query))
        role_a, role_b = {1}, {2, 3}
        allowed = np.array([row in role_a | role_b for row in range(4)])
        rows, _ = filter_candidates(candidates, (passages @ query)[candidates], allowed, 2)
        permitted = np.flatnonzero(allowed)
        expected = permitted[np.argsort(-(passages[permitted] @ query))[:2]]
        np.testing.assert_array_equal(rows, expected)
        self.assertEqual(exact_overlap(rows, expected), 1.)
        self.assertEqual(exact_overlap([1, -1], expected), .5)
        self.assertEqual(exact_overlap([-1, -1], expected), 0.)

    def test_quality_metrics_separate_overlap_and_relevance(self):
        class FixedIndex:
            def search(self, vectors, k, params=None):
                return np.array([[1., .9]], dtype=np.float32), np.array([[0, 1]])
        workload = pd.DataFrame([{"workload_id": 0, "question_id": "q", "user_id": "u",
                                  "n_relevant_permitted": 1}])
        _, _, metrics = evaluate_quality(FixedIndex(), np.ones((1, 2), dtype=np.float32), ["q"],
            workload, np.array([[1, 2]]), ["irrelevant", "relevant", "other"],
            {"u": np.array([False, True, True])}, {"q": [("relevant", 1)]},
            {"candidate_count": 2, "ef_search": 32}, 2)
        self.assertEqual(metrics.exact_overlap.iloc[0], .5)
        self.assertEqual(metrics.relevance_recall.iloc[0], 1.)
        self.assertEqual(metrics.short_result.iloc[0], 1)


class ProtocolTests(unittest.TestCase):
    def test_all_stage_orders_development_before_test(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = deepcopy(load_config())
            cfg["paths"]["data_dir"] = Path(temp)
            with patch("src.postfilter.prepare") as preparation, patch(
                    "src.postfilter.ensure_index"), patch("src.postfilter.checked_manifest"), patch(
                    "src.postfilter.input_signature", return_value={"fixture": True}), patch(
                    "src.postfilter.sweep") as stages:
                run(cfg)
                preparation.assert_called_once_with(cfg, False)
                self.assertEqual(stages.call_args_list, [call(cfg, "dev", False), call(cfg, "test", False)])

    def test_grid_has_nine_valid_configurations(self):
        grid = configurations(load_config())
        self.assertEqual(len(grid), 9)
        self.assertTrue(all(c["candidate_count"] <= c["ef_search"] for c in grid))

    def test_selection_target_fallback_and_ties(self):
        def outcome(name, overlap, latency, candidates, effort):
            return {"name": name, "minimum_level_overlap": overlap, "p50_ms": latency,
                    "candidate_count": candidates, "ef_search": effort}
        slow = outcome("qualifies", .96, 2., 100, 128)
        fast = outcome("misses", .94, .1, 5, 32)
        self.assertEqual(select_configuration([slow, fast], .95)["configuration"]["name"], "qualifies")
        fallback = select_configuration([slow, fast], .99)
        self.assertFalse(fallback["target_met"])
        self.assertEqual(fallback["configuration"]["name"], "qualifies")
        tied = [outcome("more_candidates", .96, 1., 100, 128),
                outcome("more_effort", .96, 1., 25, 512), outcome("preferred", .96, 1., 25, 128)]
        self.assertEqual(select_configuration(tied, .95)["configuration"]["name"], "preferred")

    def test_seeded_sampling_and_schedule(self):
        workload = pd.DataFrame([{"workload_id": row, "user_id": f"u{row % 3}",
                                  "access_level": "low" if row % 2 else "high",
                                  "question_type": "in_department"} for row in range(30)])
        first = sample_timing_pairs(workload, 4, 42)
        pd.testing.assert_frame_equal(first, sample_timing_pairs(workload, 4, 42))
        self.assertEqual(len(first), 8)
        schedule = timing_schedule(first, 42, 4)
        for (user, phases), (other, repeated) in zip(schedule, timing_schedule(first, 42, 4)):
            self.assertEqual(user, other)
            for ids, repeated_ids in zip(phases, repeated):
                np.testing.assert_array_equal(ids, repeated_ids)
                self.assertEqual(set(ids), set(first[first.user_id == user].workload_id))

    def test_seeded_hnsw_graph_is_reproducible(self):
        cfg = load_config()
        vectors = np.random.default_rng(42).normal(size=(40, 8)).astype(np.float32)
        faiss.normalize_L2(vectors)
        first, _ = build_hnsw(vectors, cfg["postfilter"], 42)
        second, _ = build_hnsw(vectors, cfg["postfilter"], 42)
        np.testing.assert_array_equal(faiss.vector_to_array(first.hnsw.neighbors),
                                      faiss.vector_to_array(second.hnsw.neighbors))
        for a, b in zip(first.search(vectors[:5], 5), second.search(vectors[:5], 5)):
            np.testing.assert_array_equal(a, b)

    def test_timed_requests_never_use_quality_cache(self):
        cfg = load_config()
        cfg["postfilter"]["hnsw_m"] = 4
        vectors = np.eye(4, dtype=np.float32)
        index, _ = build_hnsw(vectors, cfg["postfilter"], 42)
        class CountingIndex:
            calls = 0
            def search(self, *args, **kwargs):
                self.calls += 1
                return index.search(*args, **kwargs)
        counted = CountingIndex()
        sample = pd.DataFrame([{"workload_id": row, "question_id": "q", "user_id": "u",
                                 "access_level": "low", "question_type": "in_department",
                                 "n_relevant_permitted": 1} for row in range(2)])
        configuration = {"candidate_count": 4, "ef_search": 32}
        masks = {"u": np.ones(4, dtype=bool)}
        evaluate_quality(counted, vectors[:1], ["q"], sample, np.array([[0, 1], [0, 1]]),
                         ["p0", "p1", "p2", "p3"], masks, {"q": [("p0", 0)]}, configuration, 2)
        self.assertEqual(counted.calls, 1)
        timings, _ = measure_requests(counted, vectors, vectors[:1], ["q"], sample, masks,
                                     cfg["postfilter"], 42, 2, configuration)
        # Two requests: one warmup, three latency repetitions, one separate statistics pass each.
        self.assertEqual(counted.calls, 1 + 2 * 5)
        self.assertEqual(len(timings), 6)
        self.assertTrue((timings.distance_computations > 0).all())


class ArtifactTests(unittest.TestCase):
    def test_stale_tampered_and_completed_outputs_are_guarded(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "artifact.txt").write_text("original", encoding="utf-8")
            manifest(folder, {"seed": 42}, ["artifact.txt"])
            checked_manifest(folder, {"seed": 42})
            with self.assertRaisesRegex(ValueError, "Stale inputs"):
                checked_manifest(folder, {"seed": 43})
            with self.assertRaisesRegex(ValueError, "already exist"):
                writable(folder, False)
            (folder / "artifact.txt").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed or missing"):
                checked_manifest(folder)

    def test_missing_or_stale_selection_blocks_test_before_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = deepcopy(load_config())
            cfg["paths"]["data_dir"] = Path(temp)
            with self.assertRaisesRegex(ValueError, "frozen development selection"):
                require_selection(cfg, {"seed": 42})
            with patch("src.postfilter.input_signature", return_value={"seed": 42}), patch(
                    "src.postfilter.load_context") as load, patch(
                    "src.postfilter.evaluate_quality") as evaluate:
                with self.assertRaisesRegex(ValueError, "frozen development selection"):
                    sweep(cfg, "test")
                load.assert_not_called()
                evaluate.assert_not_called()
            root = benchmark_dir(cfg)
            (root / "dev").mkdir(parents=True)
            (root / "dev" / "meta.json").write_text("{}", encoding="utf-8")
            (root / "selection.json").write_text('{"inputs": {}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Stale development selection"):
                require_selection(cfg, {"seed": 42})

    def test_question_overlap_is_rejected(self):
        cfg = load_config()
        with patch("src.postfilter.load_queries", return_value=pd.DataFrame({"question_id": ["q"]})), patch(
                "src.postfilter.load_qrels", return_value=pd.DataFrame()):
            with self.assertRaisesRegex(ValueError, "overlap"):
                dev_inputs(cfg, ["q"])

    def test_development_preparation_preserves_original_test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = deepcopy(load_config())
            cfg["paths"]["data_dir"] = Path(temp)
            cfg["organization"]["n_departments"] = 3
            cfg["retrieval"]["k"] = 2
            cfg["postfilter"]["model_revision"] = "fixture"
            cfg["postfilter"]["expected_development_questions"] = 2
            root = Path(temp)
            for name in ("embeddings/all-mpnet-base-v2", "organization/all-mpnet-base-v2/test",
                         "reference/all-mpnet-base-v2/test"):
                (root / name).mkdir(parents=True)
                (root / name / "meta.json").write_text("original test artifact", encoding="utf-8")
            (root / "fiqa" / "qrels").mkdir(parents=True)
            (root / "fiqa" / "qrels" / "dev.tsv").write_text("fixture", encoding="utf-8")
            (root / "fiqa" / "queries.jsonl").write_text("fixture", encoding="utf-8")
            snapshot = root / "hf-cache/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/fixture"
            snapshot.mkdir(parents=True)
            (snapshot / "model.safetensors").write_text("fixture", encoding="utf-8")
            users = [{"user_id": "u", "access_level": "high", "home_department": 0,
                      "role_ids": ["r"], "department_ids": [0, 1, 2]}]
            qrels = pd.DataFrame({"question_id": ["dev0", "dev1"], "passage_id": ["p0", "p2"]})
            vectors = np.eye(3, dtype=np.float32)
            workload = build_workload(["p0", "p1", "p2"], ["dev0", "dev1"], np.arange(3), qrels, users)
            org = {"departments": pd.DataFrame({"passage_id": ["p0", "p1", "p2"], "department_id": [0, 1, 2]}),
                   "roles": [{"role_id": "r", "department_ids": [0, 1, 2]}], "users": users,
                   "workload": workload.copy()}
            emb = {"passage_ids": ["p0", "p1", "p2"], "question_ids": ["test"],
                   "passage_vectors": vectors, "question_vectors": vectors[:1]}
            queries = pd.DataFrame({"question_id": ["dev0", "dev1"], "text": ["a", "b"]})
            before = protected_hashes(cfg)
            fake_module = SimpleNamespace(SentenceTransformer=lambda *a, **kw: SimpleNamespace(device="cpu"))
            with patch("src.postfilter.load_reference", return_value={"organization": org}), patch(
                    "src.postfilter.load_embeddings", return_value=emb), patch(
                    "src.postfilter.dev_inputs", return_value=(queries, qrels)), patch(
                    "src.postfilter._encode", return_value=vectors[[0, 2]]), patch.dict(
                    "sys.modules", {"sentence_transformers": fake_module}):
                prepare(cfg)
            self.assertEqual(before, protected_hashes(cfg))
            self.assertTrue((benchmark_dir(cfg) / "prepared" / "meta.json").is_file())


if __name__ == "__main__":
    unittest.main()
