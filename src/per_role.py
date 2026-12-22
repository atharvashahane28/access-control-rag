"""Per-role HNSW indexes: each role gets its own index of only the passages it may see."""
import numpy as np

from src.postfilter_benchmark import build_hnsw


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
