"""Shared timing tests on small made-up data."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_per_role as fixtures
from src.per_role import benchmark_dir
from src.postfilter import checked_manifest, read_json
from src.postfilter_benchmark import build_hnsw
from src.timing import build_methods, matching_share, run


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
