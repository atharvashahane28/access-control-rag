"""Operating point tests on small made-up saved results."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import load_config
from src.operating_points import build, load_point, permitted_passages
from src.per_role import benchmark_dir
from src.postfilter import manifest, write_json


class OperatingPointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load_config()
        self.cfg["paths"].update(data_dir=self.root / "data", results_dir=self.root / "results")
        self.cfg["paths"]["results_dir"].mkdir()
        self.organization = {
            "users": [{"user_id": "u1", "department_ids": [0]}, {"user_id": "u2", "department_ids": [0, 1]}],
            "departments": pd.DataFrame({"passage_id": ["a", "b", "c", "d"], "department_id": [0, 0, 1, 1]}),
            "workload": pd.DataFrame({"workload_id": [10, 11], "user_id": ["u1", "u2"]})}
        self.rows = np.array([[1, 0, -1, -1, -1], [3, 0, 2, -1, -1]])
        for strategy in self.cfg["operating_points"]:
            self.save(strategy, self.rows)
        for name, options in (("load_config", {"return_value": self.cfg}), ("REPO_ROOT", {"new": self.root}),
                              ("load_organization", {"return_value": self.organization})):
            patcher = patch(f"src.operating_points.{name}", **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        load_point.cache_clear()
        self.addCleanup(load_point.cache_clear)

    def folder(self, strategy):
        return benchmark_dir(self.cfg, strategy) / "test"

    def save(self, strategy, rows, workload_ids=(10, 11)):
        """Save results the way each strategy does, including where its manifests go."""
        folder, summaries, names = self.folder(strategy), [], ["summaries.json"]
        for name in self.cfg["operating_points"][strategy].values():
            (folder / name).mkdir(parents=True, exist_ok=True)
            np.savez(folder / name / "topk.npz", passage_rows=rows, workload_ids=np.array(workload_ids),
                     scores=np.where(rows >= 0, 1.0, -np.inf))
            setting = {"candidate_count": 5} if strategy == "postfilter" else {}
            summaries.append({"name": name, **setting, "ef_search": 32,
                              "levels": {level: {"exact_overlap": .98765} for level in ("low", "medium", "high")}})
            if strategy == "postfilter":
                manifest(folder / name, {}, ["topk.npz"])
            else:
                names.append(f"{name}/topk.npz")
        write_json(folder / "summaries.json", summaries)
        manifest(folder, {}, names)

    def write(self):
        points = build(self.cfg)
        write_json(self.cfg["paths"]["results_dir"] / "operating_points.json", points)
        return points

    def test_two_points_per_strategy_in_the_handoff_format(self):
        points = self.write()
        self.assertEqual({(p["strategy"], p["kind"]) for p in points},
                         {(s, k) for s in ("postfilter", "in_search", "per_role") for k in ("lossy", "near_exact")})
        self.assertEqual(len({p["name"] for p in points}), 6)
        for point in points:
            self.assertEqual(set(point), {"name", "strategy", "settings", "kind", "test_exact_overlap", "topk_file"})
            self.assertEqual(point["test_exact_overlap"], {"low": .988, "medium": .988, "high": .988})
            self.assertTrue((self.root / point["topk_file"]).is_file())
            self.assertEqual("candidate_count" in point["settings"], point["strategy"] == "postfilter")

    def test_lookup_keeps_rank_order_and_drops_padding(self):
        for point in self.write():
            self.assertEqual(permitted_passages(point["name"], 10), ["b", "a"])
            self.assertEqual(permitted_passages(point["name"], 11), ["d", "a", "c"])
        with self.assertRaisesRegex(ValueError, "Unknown workload"):
            permitted_passages(point["name"], 99)
        with self.assertRaisesRegex(ValueError, "Unknown operating point"):
            permitted_passages("missing", 10)

    def test_forbidden_passage_is_refused(self):
        leaked = self.rows.copy()
        leaked[0, 1] = 2  # u1 may only see department 0
        for strategy in self.cfg["operating_points"]:
            self.save(strategy, leaked)
            with self.assertRaisesRegex(ValueError, "Forbidden passage"):
                build(self.cfg)
            self.save(strategy, self.rows)

    def test_changed_or_misaligned_results_are_refused(self):
        points = self.write()
        self.save("in_search", self.rows, workload_ids=(11, 10))
        with self.assertRaisesRegex(ValueError, "do not match"):
            build(self.cfg)
        for point in points:
            with open(self.root / point["topk_file"], "ab") as handle:
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "Changed or missing"):
                permitted_passages(point["name"], 10)

    def test_lossy_points_are_the_cheapest_settings(self):
        cfg = load_config()
        chosen = cfg["operating_points"]
        for strategy in ("in_search", "per_role"):
            self.assertEqual(chosen[strategy]["lossy"], f"ef{min(cfg[strategy]['ef_search_values'])}")
        post = cfg["postfilter"]
        self.assertEqual(chosen["postfilter"]["lossy"],
                         f"c{min(post['candidate_counts'])}_ef{min(post['ef_search_values'])}")


if __name__ == "__main__":
    unittest.main()
