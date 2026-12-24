"""In-search filtering: the shared HNSW index is searched with the user's permissions as a filter.

What FAISS 1.16.0 does with forbidden passages: the search still walks through them
to reach other passages, but never returns them. The filter does not make the search
continue for longer, so the work per query is the same as without a filter, and a user
with little access can still miss passages or get fewer than k results.
"""
import faiss
import numpy as np
import pandas as pd

from src.per_role import quality_record, time_requests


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
