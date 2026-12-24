"""Step 8 operating points: python -m src.operating_points

Writes results/operating_points.json: two settings per strategy for the answer experiments.
Lossy is the cheapest setting tried; near-exact is the setting frozen on development data.
The settings are named in configs/config.yaml. Nothing is searched again: the saved test
results are checked for changes and forbidden passages, then listed.

permitted_passages(name, workload_id) returns the saved passages of one question-user pair.
"""
from functools import lru_cache

import numpy as np

from src.config import REPO_ROOT, load_config, set_seed
from src.organization import load_organization
from src.per_role import benchmark_dir
from src.postfilter import checked_manifest, masks_for, read_json, write_json


def load_rows(path, workload_ids):
    """Load one saved top k after checking it against the manifest that lists it."""
    # Post-filtering keeps one manifest per setting; the other strategies keep one per split.
    folder = path.parent if (path.parent / "meta.json").exists() else path.parent.parent
    if path.relative_to(folder).as_posix() not in checked_manifest(folder)["artifact_hashes"]:
        raise ValueError(f"Not listed in its manifest: {path}")
    with np.load(path) as saved:
        if not np.array_equal(saved["workload_ids"], workload_ids):
            raise ValueError(f"Saved pairs do not match the test workload: {path}")
        return saved["passage_rows"]


def assert_permitted(rows, workload, masks):
    """Stop if any saved result contains a passage its user may not see."""
    for user_id, positions in workload.groupby("user_id").indices.items():
        found = rows[positions]
        if not masks[user_id][found[found >= 0]].all():
            raise ValueError(f"Forbidden passage in the saved results of {user_id}")


def build(cfg):
    """Describe every configured operating point in the hand-off format of AGENTS.md."""
    organization = load_organization(cfg)
    workload, masks = organization["workload"], masks_for(organization)
    points = []
    for strategy, chosen in cfg["operating_points"].items():
        folder = benchmark_dir(cfg, strategy) / cfg["dataset"]["split"]
        checked_manifest(folder)
        summaries = {summary["name"]: summary for summary in read_json(folder / "summaries.json")}
        for kind, name in chosen.items():
            if name not in summaries:
                raise ValueError(f"No saved test results for {strategy} {name}")
            path, summary = folder / name / "topk.npz", summaries[name]
            assert_permitted(load_rows(path, workload.workload_id), workload, masks)
            points.append({
                "name": f"{strategy}_{name}", "strategy": strategy,
                "settings": {key: summary[key] for key in ("candidate_count", "ef_search") if key in summary},
                "kind": kind,
                "test_exact_overlap": {level: round(values["exact_overlap"], 3)
                                       for level, values in summary["levels"].items()},
                "topk_file": path.relative_to(REPO_ROOT).as_posix()})
    return points


@lru_cache(maxsize=None)
def load_point(name):
    """Load an operating point once: its rows by workload ID, and the passage IDs they index."""
    cfg = load_config()
    points = {point["name"]: point
              for point in read_json(cfg["paths"]["results_dir"] / "operating_points.json")}
    if name not in points:
        raise ValueError(f"Unknown operating point {name}; choose from {sorted(points)}")
    organization = load_organization(cfg)
    workload_ids = organization["workload"].workload_id
    rows = load_rows(REPO_ROOT / points[name]["topk_file"], workload_ids)
    return dict(zip(workload_ids, rows)), organization["departments"].passage_id.tolist()


def permitted_passages(name, workload_id):
    """Return the saved passage IDs in rank order; fewer than k if the result was short."""
    rows, passage_ids = load_point(name)
    if workload_id not in rows:
        raise ValueError(f"Unknown workload ID {workload_id}")
    return [passage_ids[row] for row in rows[workload_id] if row >= 0]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    points = build(cfg)
    write_json(cfg["paths"]["results_dir"] / "operating_points.json", points)
    for point in points:
        print(f"{point['name']:24s} {point['kind']:11s} {point['test_exact_overlap']}")


if __name__ == "__main__":
    main()
