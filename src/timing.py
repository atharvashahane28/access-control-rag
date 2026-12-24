"""Time every strategy in one session: python -m src.timing --session NAME [--rounds N] [--force].

Speeds can only be compared if they come from the same machine and the same moment. This
script loads all indexes, then goes through every setting of every strategy, plus exact
search, for several rounds. Each round uses a new random order, so a slow moment does not
always hit the same setting. Requests, order, warm-up and repeats match the earlier runs.

Before timing, every result is compared with the saved test results. A few may differ on
another type of CPU because of rounding, so the share that matches is recorded.
Outputs go to data/benchmarks/timing/<model>/<session>/. No earlier result is changed.
"""
import argparse
import os
import platform

import faiss
import numpy as np
import pandas as pd

from src import in_search, per_role
from src.config import load_config, set_seed
from src.per_role import benchmark_dir, load_role_indexes, time_requests
from src.postfilter import (benchmark_dir as postfilter_dir, checked_manifest, input_signature,
                            load_context, manifest, single_thread, writable, write_json)
from src.postfilter_benchmark import configurations as postfilter_configurations
from src.postfilter_benchmark import filter_candidates, parameters


def exact_search(vectors, masks, k):
    """Exact search over a user's permitted passages. Building the user's index is not timed."""
    def search_for(user_id):
        allowed_rows = np.flatnonzero(masks[user_id])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors[allowed_rows], dtype=np.float32))

        def search(query):
            scores, local = index.search(np.ascontiguousarray(query[None, :], dtype=np.float32), k)
            return np.where(local[0] >= 0, allowed_rows[local[0]], -1), scores[0]
        return search
    return search_for


def postfilter_search(index, masks, k, configuration):
    def search_for(user_id):
        allowed = masks[user_id]

        def search(query):
            scores, rows = index.search(np.ascontiguousarray(query[None, :], dtype=np.float32),
                                        configuration["candidate_count"], params=parameters(configuration))
            return filter_candidates(rows[0], scores[0], allowed, k)
        return search
    return search_for


def in_search_search(index, masks, k, configuration):
    def search_for(user_id):
        user_filter = in_search.permission_filter(masks[user_id])
        return lambda query: in_search.search_user(index, query, user_filter, k, configuration)
    return search_for


def per_role_search(role_indexes, users, k, configuration):
    user_map = {user["user_id"]: user for user in users}

    def search_for(user_id):
        return lambda query: per_role.search_user(role_indexes, user_map[user_id], query, k, configuration)
    return search_for


def build_methods(cfg, context, shared, role_indexes):
    """List everything to time: (strategy, setting name, search_for)."""
    masks, k = context["masks"], cfg["retrieval"]["k"]
    methods = [("exact", "exact", exact_search(context["emb"]["passage_vectors"], masks, k))]
    methods += [("postfilter", c["name"], postfilter_search(shared, masks, k, c))
                for c in postfilter_configurations(cfg)]
    methods += [("in_search", c["name"], in_search_search(shared, masks, k, c))
                for c in per_role.configurations(cfg, "in_search")]
    methods += [("per_role", c["name"], per_role_search(role_indexes, context["org"]["users"], k, c))
                for c in per_role.configurations(cfg)]
    return methods


def saved_rows(cfg, context, strategy, name):
    """Load the test results this setting returned in its own experiment."""
    if strategy == "exact":
        return context["reference_rows"]
    folder = benchmark_dir(cfg, strategy) / cfg["dataset"]["split"]
    checked_manifest(folder / name if strategy == "postfilter" else folder)
    with np.load(folder / name / "topk.npz") as saved:
        if not np.array_equal(saved["workload_ids"], context["workload"].workload_id):
            raise ValueError(f"Saved pairs do not match the test workload: {strategy} {name}")
        return saved["passage_rows"]


def matching_share(search_for, context, expected, minimum):
    """Search every timed pair once and return the share whose passages equal the saved ones."""
    query_rows = {qid: row for row, qid in enumerate(context["ids"])}
    matches = 0
    for user_id, pairs in context["sample"].groupby("user_id"):
        search, allowed = search_for(user_id), context["masks"][user_id]
        for pair in pairs.itertuples():
            rows, _ = search(context["vectors"][query_rows[pair.question_id]])
            found = rows[rows >= 0]
            if not allowed[found].all():
                raise ValueError("Unauthorized timing result")
            wanted = expected[pair.workload_id]
            matches += set(found.tolist()) == set(wanted[wanted >= 0].tolist())
    share = matches / len(context["sample"])
    if share < minimum:
        raise ValueError(f"Only {share:.1%} of results match the saved ones")
    return share


def machine():
    """Describe the machine without naming it, because reports are public."""
    model = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            model = next((line.split(":", 1)[1].strip() for line in handle
                          if line.startswith("model name")), model)
    return {"cpu": model, "logical_cpus": os.cpu_count(), "system": platform.system(),
            "python": platform.python_version(), "faiss_options": faiss.get_compile_options().strip()}


def load_session(cfg):
    """Load the test workload, all indexes and the saved results to compare with."""
    signature = input_signature(cfg)
    context = load_context(cfg, cfg["dataset"]["split"], signature)
    folder = postfilter_dir(cfg) / "shared"
    checked_manifest(folder, signature)
    methods = build_methods(cfg, context, faiss.read_index(str(folder / "shared.faiss")),
                            load_role_indexes(cfg, context["org"]))
    saved = {(strategy, name): saved_rows(cfg, context, strategy, name) for strategy, name, _ in methods}
    return signature, context, methods, saved


def run(cfg, session, rounds=None, force=False):
    """Check every setting, then time them all in turns."""
    settings = cfg["timing"]
    rounds = settings["rounds"] if rounds is None else rounds
    if rounds < 1 or not session.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Need at least one round and a simple session name")
    folder = benchmark_dir(cfg, "timing") / session
    writable(folder, force)
    signature, context, methods, saved = load_session(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    rng, tables, loads = np.random.default_rng(cfg["seed"]), [], []
    with single_thread(cfg):
        shares = {}
        for strategy, name, search_for in methods:
            shares[f"{strategy}/{name}"] = matching_share(
                search_for, context, saved[strategy, name], settings["min_match"])
        print(f"Results match the saved ones: lowest share {min(shares.values()):.1%}", flush=True)
        for number in range(rounds):
            loads.append(os.getloadavg()[0] if hasattr(os, "getloadavg") else None)
            for position, choice in enumerate(rng.permutation(len(methods))):
                strategy, name, search_for = methods[choice]
                table = time_requests(search_for, context["vectors"], context["ids"], context["sample"],
                                      context["masks"], cfg["postfilter"], cfg["seed"])
                if strategy == "exact":  # exact search compares every permitted passage
                    table["distance_computations"] = table.user_id.map(
                        {user_id: int(mask.sum()) for user_id, mask in context["masks"].items()})
                tables.append(table.assign(round=number, position=position, strategy=strategy, name=name))
            print(f"round {number + 1}/{rounds} done; load average at its start: {loads[-1]}", flush=True)
    pd.concat(tables).to_csv(folder / "timings.csv", index=False)
    write_json(folder / "checks.json", {"matching_share": shares, "load_average": loads, "machine": machine()})
    manifest(folder, {"base": signature, "timing": settings, "rounds": rounds,
                      **{strategy: cfg[strategy] for strategy in ("in_search", "per_role")}},
             ["timings.csv", "checks.json"], n_timed_pairs=len(context["sample"]), unauthorized_results=0)
    print(f"Saved to {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="name of the output folder, for example trial")
    parser.add_argument("--rounds", type=int, help="override the number of rounds in the config")
    parser.add_argument("--force", action="store_true", help="replace this session's own outputs")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    run(cfg, args.session, args.rounds, args.force)


if __name__ == "__main__":
    main()
