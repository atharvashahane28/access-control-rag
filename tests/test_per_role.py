"""Per-role index tests on small made-up data; no checkpoint needed."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd

from src.config import load_config
from src.organization import build_workload, file_hash
from src.embed import embeddings_dir
from src.per_role import (benchmark_dir, build_all, build_role_index, configurations,
                          evaluate_quality, load_role_indexes, measure_memory, measure_requests,
                          memory_added_by, merge_results, report, role_passage_rows, search_role,
                          search_user, select_configuration, sweep)
from src.postfilter import benchmark_dir as postfilter_dir, checked_manifest, manifest
from src.postfilter_benchmark import (build_hnsw, evaluate_quality as evaluate_postfilter,
                                      measure_requests as measure_postfilter)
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


class SmallWorkload(unittest.TestCase):
    """Shared made-up users, questions and role indexes."""
    def setUp(self):
        self.cfg = load_config()
        self.k, self.settings = self.cfg["retrieval"]["k"], self.cfg["per_role"]
        self.vectors, self.departments = small_corpus()
        self.passage_ids = [f"p{row}" for row in range(60)]
        self.question_ids = [f"q{row}" for row in range(6)]
        self.queries = np.random.default_rng(7).normal(size=(6, 8)).astype(np.float32)
        roles = self.roles = [{"role_id": "medium_00", "department_ids": [0, 1]},
                              {"role_id": "low_01", "department_ids": [1]},
                              {"role_id": "low_02", "department_ids": [2]}]
        self.users = [
            {"user_id": "low", "access_level": "low", "home_department": 1,
             "role_ids": ["low_01"], "department_ids": [1]},
            {"user_id": "medium", "access_level": "medium", "home_department": 0,
             "role_ids": ["medium_00", "low_02"], "department_ids": [0, 1, 2]},
            {"user_id": "high", "access_level": "high", "home_department": 2,
             "role_ids": ["medium_00", "low_01", "low_02"], "department_ids": [0, 1, 2]}]
        # Question i is answered by passages i and i + 10, which are in different departments.
        labels = [(i, row) for i in range(6) for row in (i, i + 10)]
        qrels = pd.DataFrame([{"question_id": f"q{i}", "passage_id": f"p{row}"} for i, row in labels])
        self.relevant = {f"q{i}": [(f"p{row}", row) for row in (i, i + 10)] for i in range(6)}
        self.workload = build_workload(
            self.passage_ids, self.question_ids, self.departments, qrels, self.users)
        self.masks = {user["user_id"]: np.isin(self.departments, user["department_ids"])
                      for user in self.users}
        self.reference = np.array([exact_permitted_search(
            self.vectors, self.queries[[int(pair.question_id[1:])]],
            np.flatnonzero(self.masks[pair.user_id]), self.k)[0][0] for pair in self.workload.itertuples()])
        self.indexes = {role["role_id"]: build_role_index(
            self.vectors, self.departments, role, self.settings, self.cfg["seed"]) for role in roles}
        self.configuration = configurations(self.cfg)[-1]


class QualityTests(SmallWorkload):
    def evaluate(self, masks=None):
        results = {role_id: search_role(built, self.queries, self.k, self.configuration)
                   for role_id, built in self.indexes.items()}
        return evaluate_quality(results, self.question_ids, self.workload, self.reference,
                                self.passage_ids, masks or self.masks, self.users, self.relevant, self.k)

    def test_high_effort_has_full_overlap_and_matches_single_requests(self):
        rows, scores, metrics = self.evaluate()
        self.assertTrue((metrics.exact_overlap == 1).all())
        users = {user["user_id"]: user for user in self.users}
        for pair in self.workload.itertuples():
            single, single_scores = search_user(
                self.indexes, users[pair.user_id], self.queries[int(pair.question_id[1:])],
                self.k, self.configuration)
            self.assertEqual(rows[pair.workload_id].tolist(), single.tolist())
            np.testing.assert_allclose(scores[pair.workload_id], single_scores, rtol=1e-5)

    def test_same_columns_as_postfiltering(self):
        shared, _ = build_hnsw(self.vectors, self.cfg["postfilter"], self.cfg["seed"])
        _, _, expected = evaluate_postfilter(
            shared, self.queries, self.question_ids, self.workload, self.reference, self.passage_ids,
            self.masks, self.relevant, {"candidate_count": 25, "ef_search": 128}, self.k)
        self.assertEqual(self.evaluate()[2].columns.tolist(), expected.columns.tolist())

    def test_forbidden_results_stop_the_evaluation(self):
        masks = {user: np.zeros(60, dtype=bool) for user in self.masks}
        with self.assertRaisesRegex(ValueError, "Unauthorized"):
            self.evaluate(masks)

    def test_configurations_come_from_settings(self):
        self.assertEqual([c["name"] for c in configurations(self.cfg)], ["ef8", "ef32", "ef128", "ef512"])
        for invalid in ([], [self.k - 1], [32.0]):
            cfg = deepcopy(self.cfg)
            cfg["per_role"]["ef_search_values"] = invalid
            with self.assertRaises(ValueError):
                configurations(cfg)


class TimingTests(SmallWorkload):
    def measure(self, masks=None):
        return measure_requests(self.indexes, self.queries, self.question_ids, self.workload,
                                masks or self.masks, self.users, self.cfg["postfilter"],
                                self.cfg["seed"], self.k, self.configuration)

    def test_same_table_layout_and_repeats_as_postfiltering(self):
        shared, _ = build_hnsw(self.vectors, self.cfg["postfilter"], self.cfg["seed"])
        expected, _ = measure_postfilter(
            shared, self.vectors, self.queries, self.question_ids, self.workload, self.masks,
            self.cfg["postfilter"], self.cfg["seed"], self.k, {"candidate_count": 25, "ef_search": 128})
        timings = self.measure()
        self.assertEqual(timings.columns.tolist(), expected.columns.tolist())
        keys = ["workload_id", "repeat"]
        self.assertEqual(timings[keys].values.tolist(), expected[keys].values.tolist())
        self.assertTrue((timings.latency_ms > 0).all())

    def test_every_request_searches_again(self):
        with patch("src.per_role.search_user", wraps=search_user) as searched:
            self.measure()
        settings = self.cfg["postfilter"]
        phases = settings["timing_warmups"] + settings["timing_repetitions"]
        self.assertEqual(searched.call_count, len(self.workload) * (phases + 1))  # + distance count

    def test_distances_are_summed_over_roles(self):
        users = {user["user_id"]: user for user in self.users}
        for record in self.measure().itertuples():
            query = self.queries[[int(self.workload.question_id[record.workload_id][1:])]]
            expected = 0
            for role_id in users[record.user_id]["role_ids"]:
                faiss.cvar.hnsw_stats.reset()
                search_role(self.indexes[role_id], query, self.k, self.configuration)
                expected += faiss.cvar.hnsw_stats.ndis
            self.assertGreater(expected, 0)
            self.assertEqual(record.distance_computations, expected)

    def test_forbidden_results_stop_the_timing(self):
        with self.assertRaisesRegex(ValueError, "Unauthorized"):
            self.measure({user: np.zeros(60, dtype=bool) for user in self.masks})


class TemporaryData(SmallWorkload):
    """Build into a temporary data folder; the project's own data is never touched."""
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cfg["paths"]["data_dir"] = Path(temporary.name)
        self.folder = benchmark_dir(self.cfg) / "indexes"
        self.organization = {"roles": self.roles, "departments": pd.DataFrame(
            {"passage_id": self.passage_ids, "department_id": self.departments})}
        self.embeddings = {"passage_ids": self.passage_ids, "passage_vectors": self.vectors}
        for name, value in (("load_organization", self.organization), ("load_embeddings", self.embeddings)):
            patcher = patch(f"src.per_role.{name}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)


class SavedIndexTests(TemporaryData):
    def test_saved_indexes_give_the_same_results(self):
        build_all(self.cfg)
        loaded = load_role_indexes(self.cfg, self.organization)
        self.assertEqual(set(loaded), set(self.indexes))
        for user in self.users:
            for query in self.queries:
                before = search_user(self.indexes, user, query, self.k, self.configuration)
                after = search_user(loaded, user, query, self.k, self.configuration)
                np.testing.assert_array_equal(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])

    def test_sizes_count_duplicated_passages(self):
        build_all(self.cfg)
        meta = checked_manifest(self.folder)
        self.assertEqual(meta["total_n_passages"], 40 + 20 + 20)
        self.assertEqual(meta["total_serialized_bytes"],
                         sum(path.stat().st_size for path in self.folder.glob("*.faiss")))

    def test_finished_outputs_are_protected(self):
        build_all(self.cfg)
        with self.assertRaisesRegex(ValueError, "already exist"):
            build_all(self.cfg)
        build_all(self.cfg, force=True)

    def test_stale_or_changed_indexes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Missing completed"):
            load_role_indexes(self.cfg, self.organization)
        build_all(self.cfg)
        changed = deepcopy(self.cfg)
        changed["per_role"]["ef_search_values"] = [64]
        load_role_indexes(changed, self.organization)  # search effort does not affect the saved index
        changed["per_role"]["hnsw_m"] = 16
        with self.assertRaisesRegex(ValueError, "Stale"):
            load_role_indexes(changed, self.organization)
        embeddings_dir(self.cfg).mkdir(parents=True)
        new_input = embeddings_dir(self.cfg) / "passage_vectors.npy"
        new_input.write_bytes(b"different vectors")
        with self.assertRaisesRegex(ValueError, "Stale"):
            load_role_indexes(self.cfg, self.organization)
        new_input.unlink()
        with open(self.folder / "low_01.faiss", "ab") as handle:
            handle.write(b"x")
        with self.assertRaisesRegex(ValueError, "Changed or missing"):
            load_role_indexes(self.cfg, self.organization)

    def test_misaligned_departments_are_rejected(self):
        self.embeddings["passage_ids"] = self.passage_ids[::-1]
        with self.assertRaisesRegex(ValueError, "do not align"):
            build_all(self.cfg)
        self.assertFalse(self.folder.exists())


class SweepCase(TemporaryData):
    def setUp(self):
        super().setUp()
        prepared = postfilter_dir(self.cfg) / "prepared"
        prepared.mkdir(parents=True)
        (prepared / "meta.json").write_text("{}")
        self.root = benchmark_dir(self.cfg)
        context = {"emb": self.embeddings, "org": {**self.organization, "users": self.users},
                   "workload": self.workload, "vectors": self.queries, "ids": self.question_ids,
                   "reference_rows": self.reference, "relevant": self.relevant,
                   "sample": self.workload, "masks": self.masks}
        for name, value in (("load_context", context), ("postfilter_signature", {"protected_hashes": {}})):
            patcher = patch(f"src.per_role.{name}", return_value=value)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)


class SweepTests(SweepCase):
    def test_stages_must_run_in_order(self):
        with self.assertRaisesRegex(ValueError, "--stage build first"):
            sweep(self.cfg, "dev")
        build_all(self.cfg)
        with self.assertRaisesRegex(ValueError, "--stage dev first"):
            sweep(self.cfg, "test")
        self.load_context.assert_not_called()  # no test data was opened
        sweep(self.cfg, "dev")
        sweep(self.cfg, "test")

    def test_saved_outputs_use_the_shared_format(self):
        build_all(self.cfg)
        sweep(self.cfg, "dev")
        meta = checked_manifest(self.root / "dev")
        self.assertEqual(len(meta["artifact_hashes"]), 3 * len(configurations(self.cfg)) + 1)
        with np.load(self.root / "dev" / "ef512" / "topk.npz") as saved:
            self.assertEqual(set(saved.files), {"passage_rows", "scores", "workload_ids"})
            self.assertEqual(saved["passage_rows"].shape, (len(self.workload), self.k))
            for wid, rows in zip(saved["workload_ids"], saved["passage_rows"]):
                self.assertTrue(self.masks[self.workload.user_id[wid]][rows[rows >= 0]].all())

    def test_finished_split_is_protected(self):
        build_all(self.cfg)
        sweep(self.cfg, "dev")
        with self.assertRaisesRegex(ValueError, "already exist"):
            sweep(self.cfg, "dev")

    def test_edited_selection_blocks_test(self):
        build_all(self.cfg)
        sweep(self.cfg, "dev")
        path = self.root / "selection.json"
        path.write_text(path.read_text().replace('"ef_search": ', '"ef_search": 9'))
        with self.assertRaisesRegex(ValueError, "does not match"):
            sweep(self.cfg, "test")

    def test_selection_rule(self):
        def summary(ef, overlap, p50):
            return {"name": f"ef{ef}", "ef_search": ef, "minimum_level_overlap": overlap, "p50_ms": p50}
        reached = select_configuration([summary(32, .90, 1), summary(128, .96, 2), summary(512, .99, 5)], .95)
        self.assertEqual((reached["configuration"]["name"], reached["target_met"]), ("ef128", True))
        missed = select_configuration([summary(32, .80, 1), summary(128, .90, 2)], .95)
        self.assertEqual((missed["configuration"]["name"], missed["target_met"]), ("ef128", False))


class ReportTests(SweepCase):
    """Fixture outputs only: memory numbers are placeholders and results go to a temporary folder."""
    def finish(self, *splits):
        self.cfg["paths"]["results_dir"] = self.cfg["paths"]["data_dir"] / "results"
        build_all(self.cfg)
        for split in splits:
            sweep(self.cfg, split)
        shared = postfilter_dir(self.cfg) / "shared"
        shared.mkdir(parents=True)
        (shared / "meta.json").write_text("{}")
        size = {"n_passages": 60, "ram_bytes": 2**20, "serialized_bytes": 2**20}
        (self.root / "memory").mkdir()
        manifest(self.root / "memory", {"shared_meta_sha256": file_hash(shared / "meta.json"),
                                        "indexes_meta_sha256": file_hash(self.root / "indexes" / "meta.json")},
                 [], shared_index=size, role_indexes={**size, "ram_bytes": 3 * 2**20})
        return self.cfg["paths"]["results_dir"]

    def test_report_matches_saved_results(self):
        results = self.finish("dev", "test")
        report(self.cfg)
        for split in ("dev", "test"):
            text = (results / f"per_role_{split}.md").read_text()
            self.assertIn("Forbidden passages returned: **0**", text)
            self.assertIn("3.0 times the RAM", text)
            self.assertGreater((results / f"per_role_{split}_overlap_latency.png").stat().st_size, 0)
            table = pd.read_csv(results / f"per_role_{split}_summary.csv")
            self.assertEqual(len(table), 3 * len(configurations(self.cfg)))
            low = pd.read_csv(self.root / split / "ef512" / "metrics.csv").query("access_level == 'low'")
            row = table[(table["name"] == "ef512") & (table.access_level == "low")].iloc[0]
            self.assertAlmostEqual(row.exact_overlap, low.exact_overlap.mean())

    def test_unfinished_test_split_is_skipped(self):
        results = self.finish("dev")
        report(self.cfg)
        self.assertTrue((results / "per_role_dev.md").exists())
        self.assertFalse((results / "per_role_test.md").exists())

    def test_changed_results_are_refused(self):
        self.finish("dev")
        with open(self.root / "dev" / "ef32" / "metrics.csv", "a") as handle:
            handle.write("x")
        with self.assertRaisesRegex(ValueError, "Changed or missing"):
            report(self.cfg)


@unittest.skipUnless(Path("/proc/self/status").exists(), "memory is read from /proc")
class MemoryTests(TemporaryData):
    def test_known_allocation_is_measured(self):
        size = 64 * 2**20
        block, added = memory_added_by(lambda: np.ones(size, dtype=np.uint8))
        self.assertEqual(block.nbytes, size)
        self.assertAlmostEqual(added / size, 1, delta=.1)

    def test_both_strategies_are_recorded(self):
        signature = {"protected_hashes": {}}
        shared_folder = postfilter_dir(self.cfg) / "shared"
        shared_folder.mkdir(parents=True)
        shared, _ = build_hnsw(self.vectors, self.cfg["postfilter"], self.cfg["seed"])
        faiss.write_index(shared, str(shared_folder / "shared.faiss"))
        size = (shared_folder / "shared.faiss").stat().st_size
        manifest(shared_folder, signature, ["shared.faiss"], serialized_bytes=size)
        with patch("src.per_role.postfilter_signature", return_value=signature):
            with self.assertRaisesRegex(ValueError, "Missing completed"):
                measure_memory(self.cfg)  # role indexes are not built yet
            build_all(self.cfg)
            measure_memory(self.cfg)
            with self.assertRaisesRegex(ValueError, "already exist"):
                measure_memory(self.cfg)
        meta = checked_manifest(benchmark_dir(self.cfg) / "memory")
        self.assertEqual(meta["shared_index"]["n_passages"], 60)
        self.assertEqual(meta["shared_index"]["serialized_bytes"], size)
        self.assertEqual(meta["role_indexes"]["n_passages"], 40 + 20 + 20)
        self.assertGreaterEqual(meta["role_indexes"]["ram_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
