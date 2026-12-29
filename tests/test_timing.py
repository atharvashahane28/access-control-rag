"""Shared timing tests on small made-up data."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_per_role as fixtures
from src.per_role import benchmark_dir
from src.postfilter import checked_manifest, read_json, write_json
from src.postfilter_benchmark import build_hnsw
from src.timing import (build_methods, cost_table, matching_share, memory_needed, report, run,
                        summarize_timings)


class TimingSessionTests(fixtures.SmallWorkload):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cfg["paths"]["data_dir"] = Path(temporary.name)
        self.cfg["postfilter"].update(candidate_counts=[5, 60], ef_search_values=[512])
        for strategy in ("in_search", "per_role"):
            self.cfg[strategy]["ef_search_values"] = [512]
        shared, _ = build_hnsw(self.vectors, self.cfg["postfilter"], self.cfg["seed"])
        self.context = {"emb": {"passage_vectors": self.vectors}, "org": {"users": self.users},
                        "vectors": self.queries, "ids": self.question_ids, "sample": self.workload,
                        "workload": self.workload, "masks": self.masks, "reference_rows": self.reference}
        self.methods = build_methods(self.cfg, self.context, shared, self.indexes)
        self.saved = {(strategy, name): self.reference for strategy, name, _ in self.methods}
        self.folder = benchmark_dir(self.cfg, "timing") / "trial"
        for name, value in (("src.timing.load_session", ({}, self.context, self.methods, self.saved)),
                            ("builtins.print", None)):
            patcher = patch(name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def keep(self, *names):
        """Time only these settings, because five candidates cannot match exact search."""
        self.methods[:] = [method for method in self.methods if method[1] in names]

    def test_every_strategy_is_timed_and_generous_settings_match_exact_search(self):
        self.assertEqual({(strategy, name) for strategy, name, _ in self.methods},
                         {("exact", "exact"), ("postfilter", "c5_ef512"), ("postfilter", "c60_ef512"),
                          ("in_search", "ef512"), ("per_role", "ef512")})
        for strategy, name, search_for in self.methods:
            if name != "c5_ef512":
                self.assertEqual(matching_share(search_for, self.context, self.reference, 1), 1, strategy)

    def test_each_round_times_every_setting_with_the_same_protocol(self):
        self.keep("exact", "c60_ef512", "ef512")
        run(self.cfg, "trial", rounds=3)
        table = pd.read_csv(self.folder / "timings.csv")
        repeats = self.cfg["postfilter"]["timing_repetitions"]
        sizes = table.groupby(["round", "strategy", "name"]).size()
        self.assertEqual(len(sizes), 3 * 4)
        self.assertTrue((sizes == len(self.workload) * repeats).all())
        for _, group in table.groupby("round"):
            self.assertEqual(sorted(group.position.unique()), [0, 1, 2, 3])
        orders = table.groupby("round").apply(
            lambda group: tuple(group.drop_duplicates("position").sort_values("position").strategy),
            include_groups=False)
        self.assertGreater(orders.nunique(), 1)
        exact = table[table.strategy == "exact"]
        self.assertEqual(exact.distance_computations.tolist(),
                         [self.masks[user].sum() for user in exact.user_id])
        checks = read_json(self.folder / "checks.json")
        self.assertEqual(set(checks["matching_share"].values()), {1.0})
        self.assertTrue(checks["machine"]["cpu"])

    def test_finished_sessions_are_protected(self):
        self.keep("ef512")
        run(self.cfg, "trial", rounds=1)
        checked_manifest(self.folder)
        with self.assertRaisesRegex(ValueError, "already exist"):
            run(self.cfg, "trial", rounds=1)
        for session, rounds in (("../escape", 1), ("other", 0)):
            with self.assertRaisesRegex(ValueError, "Need at least one round"):
                run(self.cfg, session, rounds=rounds)

    def test_results_that_changed_stop_the_run_before_timing(self):
        self.keep("ef512")
        for key in self.saved:
            self.saved[key] = np.roll(self.reference, 1, axis=0)
        with patch("src.timing.time_requests") as timed, self.assertRaisesRegex(ValueError, "match the saved"):
            run(self.cfg, "trial", rounds=1)
        timed.assert_not_called()
        self.assertFalse((self.folder / "meta.json").exists())

    def test_forbidden_passage_stops_the_run(self):
        forbidden = int(np.flatnonzero(~self.masks["low"])[0])
        leak = np.array([forbidden, -1, -1, -1, -1])
        self.methods[:] = [("in_search", "leak", lambda user_id: lambda query: (leak, None))]
        self.saved["in_search", "leak"] = self.reference
        with self.assertRaisesRegex(ValueError, "Unauthorized"):
            run(self.cfg, "trial", rounds=1)

    def test_summary_uses_the_median_repeat_and_the_median_round(self):
        rows = [{"strategy": "in_search", "name": "ef32", "round": number, "workload_id": wid,
                 "access_level": level, "latency_ms": base * number + extra, "distance_computations": 10}
                for number, base in ((1, 1), (2, 1), (3, 10))  # round 3 is slow: 30 instead of 3
                for wid, level in enumerate(("low", "medium", "high"))
                for extra in (0, 0, 100)]  # one slow repeat per pair
        row = summarize_timings(pd.DataFrame(rows)).loc[("in_search", "ef32")]
        self.assertEqual((row.p50_fastest_round, row.p50_ms, row.p50_slowest_round), (1, 2, 30))
        self.assertEqual((row.p50_ms_low, row.distance_computations_mean), (2, 10))

    def test_costs_cover_exact_search_and_every_operating_point(self):
        self.keep("exact", "c60_ef512", "ef512")
        run(self.cfg, "trial", rounds=3)
        timings = pd.read_csv(self.folder / "timings.csv")
        points = [{"name": "postfilter_c60_ef512", "strategy": "postfilter"},
                  {"name": "in_search_ef512", "strategy": "in_search"},
                  {"name": "per_role_ef512", "strategy": "per_role"}]
        memory = {"exact": 1., "postfilter": 2., "in_search": 2., "per_role": 3.}
        costs = cost_table(timings, points, memory, "trial")
        self.assertEqual(list(costs), ["session", "source", "access_level", "p50_ms", "p95_ms", "memory_mib"])
        self.assertEqual(set(zip(costs.source, costs.access_level)),
                         {(source, level) for source in ["reference", *(p["name"] for p in points)]
                          for level in ("low", "medium", "high")})
        self.assertTrue((costs.p50_ms <= costs.p95_ms).all())
        summary = summarize_timings(timings)
        found = costs.set_index(["source", "access_level"]).p50_ms
        self.assertAlmostEqual(found["per_role_ef512", "low"], summary.loc[("per_role", "ef512"), "p50_ms_low"])
        self.assertAlmostEqual(found["reference", "high"], summary.loc[("exact", "exact"), "p50_ms_high"])

    def test_memory_counts_every_user(self):
        masks = {"a": np.arange(16) < 4, "b": np.arange(16) < 12}
        memory = {"shared_index": {"ram_bytes": 2**20}, "role_indexes": {"ram_bytes": 3 * 2**20}}
        needed = memory_needed(memory, masks, dimensions=8)
        self.assertEqual(needed["exact"] * 2**20, (4 + 12) * 8 * 4)
        self.assertEqual(needed["in_search"] * 2**20, 2**20 + 2 * 2)  # 16 passages take 2 bytes per user
        self.assertEqual((needed["postfilter"], needed["per_role"]), (needed["in_search"], 3))

    def test_report_matches_the_session(self):
        self.keep("exact", "c60_ef512", "ef512")
        run(self.cfg, "trial", rounds=2)
        for strategy, name in (("postfilter", "c60_ef512"), ("in_search", "ef512"), ("per_role", "ef512")):
            folder = benchmark_dir(self.cfg, strategy) / "test"
            folder.mkdir(parents=True)
            write_json(folder / "summaries.json", [{"name": name, "levels": {
                level: {"exact_overlap": .75} for level in ("low", "medium", "high")}}])
        results = self.cfg["paths"]["results_dir"] = Path(self.cfg["paths"]["data_dir"]) / "results"
        with patch("src.timing.input_signature", return_value={}), patch("src.timing.write_costs"):
            report(self.cfg, "trial")
            with open(self.folder / "timings.csv", "a", encoding="utf-8") as handle:
                handle.write("x")
            with self.assertRaisesRegex(ValueError, "Changed or missing"):
                report(self.cfg, "trial")
        table = pd.read_csv(results / "timing_test_summary.csv").set_index("strategy")
        self.assertEqual(table.overlap_low.to_dict(),
                         {"exact": 1, "postfilter": .75, "in_search": .75, "per_role": .75})
        self.assertTrue((table.p50_fastest_round <= table.p50_ms).all())
        self.assertIn("2 rounds in random order", (results / "timing_test.md").read_text())
        self.assertTrue((results / "timing_test_overlap_latency.png").exists())
