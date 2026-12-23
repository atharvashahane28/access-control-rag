"""CPU export of the frozen test contexts. No retrieval or generation."""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import REPO_ROOT, load_config, set_seed
from src.data import load_corpus, load_queries
from src.embed import load_embeddings
from src.postfilter import masks_for
from src.reference import load_reference
from src.rag.preview import permitted_ids, render
from src.rag.sample import draw
from src.rag.generation import check_points, encode, sha, save_once


def saved_rows(path, workload_ids, k):
    with np.load(path, allow_pickle=False) as arrays:
        rows, scores = arrays["passage_rows"], arrays["scores"]
        if not np.array_equal(arrays["workload_ids"], workload_ids):
            raise ValueError(f"Workload mismatch in {path}")
        if (rows.shape != (len(workload_ids), k) or scores.shape != rows.shape
                or rows.dtype.kind != "i" or np.any(rows < -1)
                or np.any((rows[:, :-1] == -1) & (rows[:, 1:] != -1))
                or not np.isneginf(scores[rows == -1]).all()
                or not np.isfinite(scores[rows != -1]).all()):
            raise ValueError(f"Invalid top-k arrays in {path}")
        return rows


def load_point(point, workload_ids, k):
    path = (REPO_ROOT / point["topk_file"]).resolve()
    base = (REPO_ROOT / "data/benchmarks" / point["strategy"]).resolve()
    if not path.is_relative_to(base) or "test" not in path.relative_to(base).parts or path.name != "topk.npz":
        raise ValueError(f"Expected test artifacts for {point['name']}")
    with path.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    # Post-filtering records a manifest per setting. Per-role records one per split.
    for folder in (path.parent, path.parent.parent):
        meta = folder / "meta.json"
        if meta.is_file():
            hashes = json.loads(meta.read_bytes())["artifact_hashes"]
            if hashes.get(path.relative_to(folder).as_posix()) == fingerprint:
                return saved_rows(path, workload_ids, k), fingerprint
    raise ValueError(f"No matching artifact hash for {path}")


def prepare(cfg):
    if cfg["dataset"]["split"] != "test":
        raise ValueError("Expected test split")
    ref = load_reference(cfg)
    org = ref["organization"]
    workload = org["workload"]
    sample = draw(workload, cfg["answer_sampling"]["quotas"], cfg["seed"])
    raw = (cfg["paths"]["results_dir"] / "answer_sample.csv").read_bytes()
    if raw.decode().replace("\r\n", "\n") != sample.to_csv(index=False, lineterminator="\n"):
        raise ValueError("Sample differs from the frozen workload draw")
    ids = load_embeddings(cfg)["passage_ids"]
    if ids != org["departments"].passage_id.tolist():
        raise ValueError("Permission and embedding order differ")
    masks = masks_for(org)
    corpus = load_corpus(cfg).set_index("passage_id").text
    queries = load_queries(cfg).set_index("question_id").text
    if not corpus.index.is_unique or not queries.index.is_unique:
        raise ValueError("Duplicate corpus or question ID")
    indices = workload.set_index("workload_id").index.get_indexer(sample.workload_id)
    if (indices < 0).any():
        raise ValueError("Unknown workload ID")
    pairs = sample.to_dict("records")
    for pair in pairs:
        pair["contexts"] = {}

    def add(name, rows):
        for pair, idx in zip(pairs, indices, strict=True):
            pids = permitted_ids(rows[idx], ids, masks[pair["user_id"]])
            texts = [corpus.at[pid] for pid in pids]
            pair["contexts"][name] = dict(passage_ids=pids,
                                          prompt=render(queries.at[pair["question_id"]], texts))

    add("reference", ref["topk"]["passage_rows"])
    return raw, workload.workload_id.to_numpy(), pairs, add


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    handoff = cfg["paths"]["results_dir"] / "operating_points.json"
    raw, workload_ids, pairs, add = prepare(cfg)
    print(f"Verified {len(pairs)} exact permitted reference contexts")
    if not handoff.is_file():
        raise SystemExit("Waiting for Step 8 operating_points.json. No bundle exported.")
    points = json.loads(handoff.read_bytes())
    check_points(points, cfg["generation"])
    k = cfg["retrieval"]["k"]
    for point in points:
        rows, fingerprint = load_point(point, workload_ids, k)
        add(point["name"], rows)
        point["artifact_sha256"] = fingerprint
    bundle = dict(split="test", seed=cfg["seed"], settings=cfg["rag"], k=k,
                  generation=cfg["generation"], sample_sha256=sha(raw), points=points, pairs=pairs)
    dest = cfg["paths"]["data_dir"] / "rag/full"
    dest.mkdir(parents=True, exist_ok=True)
    data = encode(bundle)
    save_once(dest / "contexts.json", data)
    save_once(dest / "contexts.sha256", sha(data).encode())
    print("Verified export:", dest, sha(data))


if __name__ == "__main__":
    main()
