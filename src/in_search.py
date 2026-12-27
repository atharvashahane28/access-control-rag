"""In-search filtering: python -m src.in_search --stage {dev,test,report} [--force].

The shared HNSW index is searched with the user's permissions as a filter.

What FAISS 1.16.0 does with forbidden passages: the search still walks through them
to reach other passages, but never returns them. The filter does not make the search
continue for longer, so the work per query is the same as without a filter, and a user
with little access can still miss passages or get fewer than k results.

Run dev first: test refuses to start until dev has frozen a setting. report can be
repeated safely and needs the per-role memory stage, which measures the shared index.
Large outputs go to data/benchmarks/in_search/<model>/, small reports to results/in_search_*.
"""
import argparse

import faiss
import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.organization import load_organization
from src.per_role import (memory_row, quality_record, report_splits, run_split, saved_memory,
                          time_requests)
from src.postfilter import benchmark_dir as postfilter_dir, checked_manifest


def permission_filter(allowed):
    """Turn a user's True/False mask over all passages into a FAISS filter (one bit per passage)."""
    if not allowed.any():
        raise ValueError("User has no permitted passages")
    return faiss.IDSelectorBitmap(np.packbits(allowed, bitorder="little"))


def search_filtered(index, queries, user_filter, k, configuration):
    """Search one or more questions with one user's filter.

    Returns passage rows and scores with one line per question, best first, padded
    with row -1 and score -inf.
    """
    params = faiss.SearchParametersHNSW(efSearch=configuration["ef_search"], sel=user_filter)
    scores, rows = index.search(np.ascontiguousarray(queries, dtype=np.float32), k, params=params)
    scores[rows < 0] = -np.inf
    return rows, scores


def search_user(index, query, user_filter, k, configuration):
    """Return the user's top k permitted passages for one question."""
    rows, scores = search_filtered(index, query[None, :], user_filter, k, configuration)
    return rows[0], scores[0]


def evaluate_quality(index, vectors, question_ids, workload, reference_rows, passage_ids,
                     allowed_masks, relevant, configuration, k):
    """Measure accuracy on every question-user pair, with the same columns as post-filtering.

    Each user's questions are searched together, which is only a shortcut for accuracy.
    """
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    all_rows = np.full((len(workload), k), -1, dtype=np.int64)
    all_scores = np.full((len(workload), k), -np.inf, dtype=np.float32)
    for user_id, group in workload.groupby("user_id", sort=True):
        queries = vectors[[query_rows[qid] for qid in group.question_id]]
        positions = group.workload_id.to_numpy()
        all_rows[positions], all_scores[positions] = search_filtered(
            index, queries, permission_filter(allowed_masks[user_id]), k, configuration)
    metrics = pd.DataFrame([
        quality_record(pair, all_rows[pair["workload_id"]], reference_rows, passage_ids,
                       allowed_masks[pair["user_id"]], relevant, k)
        for pair in workload.to_dict("records")])
    return all_rows, all_scores, metrics


def measure_requests(index, question_vectors, question_ids, sample, allowed_masks,
                     settings, seed, k, configuration):
    """Time filtered requests. Each user's filter is made once, before timing starts, like
    the permission masks of post-filtering."""
    def search_for(user_id):
        user_filter = permission_filter(allowed_masks[user_id])
        return lambda query: search_user(index, query, user_filter, k, configuration)

    return time_requests(search_for, question_vectors, question_ids, sample, allowed_masks, settings, seed)


def sweep(cfg, split, force=False):
    """Run the in-search experiment on one split."""
    def prepare(context, base):
        k, shared = cfg["retrieval"]["k"], postfilter_dir(cfg) / "shared"
        checked_manifest(shared, base)
        index = faiss.read_index(str(shared / "shared.faiss"))
        if index.ntotal != len(context["emb"]["passage_ids"]):
            raise ValueError("Shared index passage count changed")

        def measure(configuration):
            quality = evaluate_quality(
                index, context["vectors"], context["ids"], context["workload"], context["reference_rows"],
                context["emb"]["passage_ids"], context["masks"], context["relevant"], configuration, k)
            timings = measure_requests(
                index, context["vectors"], context["ids"], context["sample"], context["masks"],
                cfg["postfilter"], cfg["seed"], k, configuration)
            return *quality, timings
        return measure

    run_split(cfg, split, "in_search", prepare, force)


def report(cfg):
    """Write the in-search reports."""
    org, memory = load_organization(cfg), saved_memory(cfg)
    filter_bytes = len(np.packbits(np.zeros(len(org["departments"]), dtype=bool)))
    report_splits(
        cfg, "in_search", "In-search filtering",
        "The shared HNSW index is searched with the user's permissions as a FAISS filter. The search still "
        "walks through forbidden passages to reach others, but never returns them. The filter does not "
        "make it search for longer, so results can be short.",
        ["| Index | Stored passages | RAM (MiB) | File size (MiB) |", "|---|---:|---:|---:|",
         memory_row("One shared index", memory["shared_index"]), "",
         f"Each user also needs a permission filter of {filter_bytes:,} bytes (one bit per passage), or "
         f"{filter_bytes * len(org['users']) / 2**20:.2f} MiB for all {len(org['users'])} users."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "test", "report"), required=True)
    parser.add_argument("--force", action="store_true", help="replace this stage's own outputs")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    if args.stage == "report":
        report(cfg)
    else:
        sweep(cfg, args.stage, args.force)


if __name__ == "__main__":
    main()
