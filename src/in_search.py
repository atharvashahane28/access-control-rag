"""In-search filtering: the shared HNSW index is searched with the user's permissions as a filter.

What FAISS 1.16.0 does with forbidden passages: the search still walks through them
to reach other passages, but never returns them. The filter does not make the search
continue for longer, so the work per query is the same as without a filter, and a user
with little access can still miss passages or get fewer than k results.
"""
import faiss
import numpy as np


def permission_filter(allowed):
    """Turn a user's True/False mask over all passages into a FAISS filter (one bit per passage)."""
    if not allowed.any():
        raise ValueError("User has no permitted passages")
    return faiss.IDSelectorBitmap(np.packbits(allowed, bitorder="little"))


def search_user(index, query, user_filter, k, configuration):
    """Return the user's top k permitted passages, padded with row -1 and score -inf."""
    params = faiss.SearchParametersHNSW(efSearch=configuration["ef_search"], sel=user_filter)
    scores, rows = index.search(np.ascontiguousarray(query[None, :], dtype=np.float32), k, params=params)
    rows, scores = rows[0], scores[0]
    scores[rows < 0] = -np.inf
    return rows, scores
