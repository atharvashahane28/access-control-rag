"""Per-role HNSW indexes: python -m src.per_role --stage build [--force].

Each role gets its own index of only the passages it may see. Large outputs go to
data/benchmarks/per_role/<model>/; the shared checkpoint files are only read.
"""
import argparse
import time

import faiss
import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.embed import load_embeddings
from src.organization import load_organization
from src.postfilter import (assert_protected, checked_manifest, manifest, protected_hashes,
                            writable)
from src.postfilter_benchmark import build_hnsw, exact_overlap, parameters, timing_schedule
from src.reference import relevance_metrics


def role_passage_rows(departments, role):
    """Return the corpus rows of every passage in the role's departments, in ascending order."""
    rows = np.flatnonzero(np.isin(departments, role["department_ids"]))
    if len(rows) == 0:
        raise ValueError(f"Role has no passages: {role['role_id']}")
    return rows


def build_role_index(passage_vectors, departments, role, settings, seed):
    """Build one role's index.

    FAISS numbers the vectors inside each index 0, 1, 2, ... so `rows` maps those
    local numbers back to corpus rows: corpus row = rows[local number].
    """
    if len(passage_vectors) != len(departments):
        raise ValueError("Passage vectors and departments do not align")
    rows = role_passage_rows(departments, role)
    index, seconds = build_hnsw(passage_vectors[rows], settings, seed)
    return {"role_id": role["role_id"], "index": index, "rows": rows, "build_seconds": seconds}


def configurations(cfg):
    """One configuration per efSearch value, the only setting that varies."""
    efforts = sorted(set(cfg["per_role"]["ef_search_values"]))
    if not efforts or any(not isinstance(v, int) or v < cfg["retrieval"]["k"] for v in efforts):
        raise ValueError("Per-role efSearch values must be integers >= k")
    return [{"name": f"ef{ef}", "ef_search": ef} for ef in efforts]


def search_role(built, queries, k, configuration):
    """Search one role's index with one or more questions.

    Returns corpus rows and scores with one line per question, best first,
    padded with row -1 and score -inf.
    """
    scores, local = built["index"].search(
        np.ascontiguousarray(queries, dtype=np.float32), k, params=parameters(configuration))
    found = local >= 0
    rows = np.full(local.shape, -1, dtype=np.int64)
    rows[found] = built["rows"][local[found]]
    scores[~found] = -np.inf
    return rows, scores


def merge_results(results, k):
    """Combine (rows, scores) from several roles into one top k.

    A passage found through two roles is kept once. Equal scores are ordered by
    corpus row. Missing results are padded with row -1 and score -inf.
    """
    best = {}
    for rows, scores in results:
        for row, score in zip(rows.tolist(), scores.tolist()):
            if row >= 0:
                best[row] = max(score, best.get(row, -np.inf))
    top = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]
    merged_rows = np.full(k, -1, dtype=np.int64)
    merged_scores = np.full(k, -np.inf, dtype=np.float32)
    for position, (row, score) in enumerate(top):
        merged_rows[position], merged_scores[position] = row, score
    return merged_rows, merged_scores


def search_user(role_indexes, user, query, k, configuration):
    """Search every role the user holds and return their merged top k.

    `role_indexes` maps each role_id to the output of build_role_index.
    """
    results = [search_role(role_indexes[role_id], query[None, :], k, configuration)
               for role_id in user["role_ids"]]
    return merge_results([(rows[0], scores[0]) for rows, scores in results], k)


def evaluate_quality(role_results, question_ids, workload, reference_rows,
                     passage_ids, allowed_masks, users, relevant, k):
    """Measure accuracy on every question-user pair, with the same columns as post-filtering.

    `role_results` maps each role_id to search_role's output for all questions, so
    each role index is searched once instead of once per user. This shortcut is for
    accuracy only; timing must search again for every request.
    """
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    user_roles = {user["user_id"]: user["role_ids"] for user in users}
    all_rows = np.full((len(workload), k), -1, dtype=np.int64)
    all_scores = np.full((len(workload), k), -np.inf, dtype=np.float32)
    records = []
    for pair in workload.to_dict("records"):
        wid, question = pair["workload_id"], query_rows[pair["question_id"]]
        allowed = allowed_masks[pair["user_id"]]
        rows, scores = merge_results(
            [(role_results[role_id][0][question], role_results[role_id][1][question])
             for role_id in user_roles[pair["user_id"]]], k)
        valid_rows = rows[rows >= 0]
        if not allowed[valid_rows].all():
            raise ValueError("Unauthorized per-role results")
        wanted = {pid for pid, row in relevant[pair["question_id"]] if allowed[row]}
        if len(wanted) != pair["n_relevant_permitted"]:
            raise ValueError("Workload relevance counts no longer match permissions")
        all_rows[wid], all_scores[wid] = rows, scores
        records.append({**pair, "exact_overlap": exact_overlap(rows, reference_rows[wid]),
                        **relevance_metrics([passage_ids[r] for r in valid_rows], wanted, k),
                        "n_returned": len(valid_rows), "short_result": int(len(valid_rows) < k),
                        "empty_result": int(len(valid_rows) == 0), "unauthorized_results": 0})
    return all_rows, all_scores, pd.DataFrame(records)


def measure_requests(role_indexes, question_vectors, question_ids, sample, allowed_masks,
                     users, settings, seed, k, configuration):
    """Time single requests in the same order and with the same repeats as post-filtering.

    Every request searches all of the user's role indexes again and merges them.
    Distance computations are summed over those roles in a separate untimed pass.
    The caller limits the CPU threads.
    """
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    user_map = {user["user_id"]: user for user in users}
    pairs = {int(pair["workload_id"]): pair for pair in sample.to_dict("records")}
    warmups, repeats = settings["timing_warmups"], settings["timing_repetitions"]
    records = []
    for user_id, phases in timing_schedule(sample, seed, warmups + repeats):
        user, allowed = user_map[user_id], allowed_masks[user_id]

        def request(wid):
            query = question_vectors[query_rows[pairs[wid]["question_id"]]]
            return search_user(role_indexes, user, query, k, configuration)

        for phase, ordered_ids in enumerate(phases):
            for wid in map(int, ordered_ids):
                start = time.perf_counter_ns()
                rows, _ = request(wid)
                milliseconds = (time.perf_counter_ns() - start) / 1e6
                if not allowed[rows[rows >= 0]].all():
                    raise ValueError("Unauthorized timing result")
                if phase >= warmups:
                    records.append({"workload_id": wid, "user_id": user_id,
                                    "access_level": pairs[wid]["access_level"],
                                    "question_type": pairs[wid]["question_type"],
                                    "repeat": phase - warmups, "latency_ms": milliseconds})
        distances = {}
        for wid in map(int, phases[0]):
            faiss.cvar.hnsw_stats.reset()
            request(wid)
            distances[wid] = int(faiss.cvar.hnsw_stats.ndis)
        for record in records[-len(phases[0]) * repeats:]:
            record["distance_computations"] = distances[record["workload_id"]]
    return pd.DataFrame(records).sort_values(["workload_id", "repeat"])


def benchmark_dir(cfg):
    return cfg["paths"]["data_dir"] / "benchmarks" / "per_role" / cfg["embedding"]["model"].split("/")[-1]


def index_signature(cfg):
    """Everything the saved indexes depend on; a change makes them stale."""
    return {"schema_version": 1, "seed": cfg["seed"],
            "build": {key: cfg["per_role"][key] for key in ("hnsw_m", "ef_construction", "n_threads")},
            "protected_hashes": protected_hashes(cfg),
            "faiss_version": faiss.__version__, "numpy_version": np.__version__}


def build_all(cfg, force=False):
    """Build and save one index per role, one at a time to limit memory use."""
    folder = benchmark_dir(cfg) / "indexes"
    writable(folder, force)
    signature = index_signature(cfg)
    org, emb = load_organization(cfg), load_embeddings(cfg)
    if org["departments"].passage_id.tolist() != emb["passage_ids"]:
        raise ValueError("Department rows do not align with saved passage embeddings")
    departments = org["departments"].department_id.to_numpy()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    details = {}
    for number, role in enumerate(org["roles"], start=1):
        built = build_role_index(emb["passage_vectors"], departments, role, cfg["per_role"], cfg["seed"])
        path = folder / f"{role['role_id']}.faiss"
        faiss.write_index(built["index"], str(path))
        details[role["role_id"]] = {"n_passages": len(built["rows"]), "build_seconds": built["build_seconds"],
                                    "serialized_bytes": path.stat().st_size}
        print(f"[{number}/{len(org['roles'])}] {role['role_id']}: {len(built['rows'])} passages, "
              f"{built['build_seconds']:.1f}s", flush=True)
    assert_protected(cfg, signature["protected_hashes"])
    totals = {f"total_{key}": sum(role[key] for role in details.values())
              for key in ("n_passages", "build_seconds", "serialized_bytes")}
    manifest(folder, signature, [f"{role_id}.faiss" for role_id in details], roles=details, **totals)
    print(f"Saved {len(details)} role indexes: {totals['total_n_passages']} stored passages, "
          f"{totals['total_serialized_bytes'] / 2**20:.1f} MiB, {totals['total_build_seconds']:.1f}s.", flush=True)


def load_role_indexes(cfg, organization):
    """Load every saved role index after checking it is complete, unchanged and current."""
    folder = benchmark_dir(cfg) / "indexes"
    checked_manifest(folder, index_signature(cfg))
    departments = organization["departments"].department_id.to_numpy()
    loaded = {}
    for role in organization["roles"]:
        rows = role_passage_rows(departments, role)
        index = faiss.read_index(str(folder / f"{role['role_id']}.faiss"))
        if index.ntotal != len(rows):
            raise ValueError(f"Role index passage count changed: {role['role_id']}")
        loaded[role["role_id"]] = {"role_id": role["role_id"], "index": index, "rows": rows}
    return loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build",), required=True)
    parser.add_argument("--force", action="store_true", help="replace this stage's own outputs")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    build_all(cfg, args.force)


if __name__ == "__main__":
    main()
