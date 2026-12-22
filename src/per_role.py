"""Per-role HNSW indexes: each role gets its own index of only the passages it may see."""
import numpy as np

from src.postfilter_benchmark import build_hnsw, parameters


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


def search_role(built, query, k, configuration):
    """Search one role's index; return corpus rows and scores, best first."""
    scores, local = built["index"].search(
        np.ascontiguousarray(query[None, :], dtype=np.float32), k, params=parameters(configuration))
    found = local[0] >= 0
    return built["rows"][local[0][found]], scores[0][found]


def merge_results(results, k):
    """Combine (rows, scores) from several roles into one top k.

    A passage found through two roles is kept once. Equal scores are ordered by
    corpus row. Missing results are padded with row -1 and score -inf.
    """
    best = {}
    for rows, scores in results:
        for row, score in zip(rows.tolist(), scores.tolist()):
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
    return merge_results(
        [search_role(role_indexes[role_id], query, k, configuration) for role_id in user["role_ids"]], k)
