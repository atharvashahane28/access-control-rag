"""Shared HNSW post-filtering: python -m src.postfilter --stage all [--force].

All artifacts are isolated from the original embeddings/organization/reference.
Development selection is frozen before any test strategy evaluation is allowed.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import platform

import faiss
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.check_embeddings import check_vectors
from src.config import load_config, set_seed
from src.data import dataset_dir, load_qrels, load_queries
from src.embed import _encode, embeddings_dir, load_embeddings
from src.organization import (build_workload, file_hash, organization_dir,
                              validate_organization, write_json)
from src.postfilter_benchmark import (build_hnsw, configurations, evaluate_quality,
                                     measure_requests, sample_timing_pairs,
                                     select_configuration, summarize)
from src.reference import exact_permitted_search, load_reference, reference_dir


def benchmark_dir(cfg):
    return cfg["paths"]["data_dir"] / "benchmarks" / "postfilter" / cfg["embedding"]["model"].split("/")[-1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protected_hashes(cfg):
    """Hash every existing file in the three original test-artifact directories."""
    root = cfg["paths"]["data_dir"]
    folders = (embeddings_dir(cfg), organization_dir(cfg), reference_dir(cfg))
    return {str(path.relative_to(root)).replace("\\", "/"): file_hash(path)
            for folder in folders for path in sorted(folder.rglob("*")) if path.is_file()}


def assert_protected(cfg, expected):
    if protected_hashes(cfg) != expected:
        raise ValueError("Original embeddings or test artifacts changed; benchmark stopped")


def input_signature(cfg):
    dev = cfg["postfilter"]["development_split"]
    return {"schema_version": 1, "seed": cfg["seed"], "k": cfg["retrieval"]["k"],
            "postfilter": cfg["postfilter"], "embedding": cfg["embedding"],
            "test_split": cfg["dataset"]["split"], "protected_hashes": protected_hashes(cfg),
            "queries_sha256": file_hash(dataset_dir(cfg) / "queries.jsonl"),
            "dev_qrels_sha256": file_hash(dataset_dir(cfg) / "qrels" / f"{dev}.tsv"),
            "faiss_version": faiss.__version__, "numpy_version": np.__version__}


def manifest(folder, inputs, names, **details):
    meta = {"inputs": inputs, "created_utc": datetime.now(timezone.utc).isoformat(),
            "artifact_hashes": {name: file_hash(folder / name) for name in names}, **details}
    write_json(folder / "meta.json", meta)
    return meta


def checked_manifest(folder, inputs=None):
    if not (folder / "meta.json").exists():
        raise ValueError(f"Missing completed artifacts: {folder}")
    meta = read_json(folder / "meta.json")
    if inputs is not None and meta["inputs"] != inputs:
        raise ValueError(f"Stale inputs/settings in {folder}; rebuild this stage with --force")
    for name, expected in meta["artifact_hashes"].items():
        path = folder / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Changed or missing artifact: {path}")
    return meta


def writable(folder, force):
    if (folder / "meta.json").exists() and not force:
        raise ValueError(f"Completed artifacts already exist: {folder}; use --force to replace")


@contextmanager
def single_thread(cfg):
    old = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(cfg["postfilter"]["n_threads"])
    try:
        with threadpool_limits(limits=cfg["postfilter"]["n_threads"]):
            yield
    finally:
        faiss.omp_set_num_threads(old)


def dev_inputs(cfg, test_question_ids):
    dev_cfg = deepcopy(cfg)
    dev_cfg["dataset"]["split"] = cfg["postfilter"]["development_split"]
    queries, qrels = load_queries(dev_cfg), load_qrels(dev_cfg)
    if set(queries.question_id) & set(test_question_ids):
        raise ValueError("Development and test question IDs overlap")
    if len(queries) != cfg["postfilter"]["expected_development_questions"]:
        raise ValueError("Unexpected cleaned development question count")
    return queries, qrels


def masks_for(organization):
    departments = organization["departments"].department_id.to_numpy()
    return {u["user_id"]: np.isin(departments, u["department_ids"]) for u in organization["users"]}


def development_reference(cfg, emb, org, workload, vectors, ids):
    k = cfg["retrieval"]["k"]
    rows = np.full((len(workload), k), -1, dtype=np.int64)
    scores = np.full((len(workload), k), -np.inf, dtype=np.float32)
    query_rows = {qid: row for row, qid in enumerate(ids)}
    masks = masks_for(org)
    for user, group in workload.groupby("user_id", sort=True):
        query = vectors[[query_rows[qid] for qid in group.question_id]]
        found, similarities, _, _ = exact_permitted_search(
            emb["passage_vectors"], query, np.flatnonzero(masks[user]), k)
        positions = group.workload_id.to_numpy()
        rows[positions], scores[positions] = found, similarities
        if not masks[user][found[found >= 0]].all():
            raise ValueError("Unauthorized development reference result")
    return rows, scores


def prepare(cfg, force=False):
    folder = benchmark_dir(cfg) / "prepared"
    writable(folder, force)
    before = protected_hashes(cfg)
    original = load_reference(cfg)
    org, emb = original["organization"], load_embeddings(cfg)
    queries, qrels = dev_inputs(cfg, emb["question_ids"])
    if org["departments"].passage_id.tolist() != emb["passage_ids"]:
        raise ValueError("Department rows do not align with saved passage embeddings")
    cache = cfg["paths"]["data_dir"] / "hf-cache" / "hub"
    snapshot = (cache / ("models--" + cfg["embedding"]["model"].replace("/", "--"))
                / "snapshots" / cfg["postfilter"]["model_revision"])
    if not (snapshot / "model.safetensors").exists():
        raise ValueError(f"Pinned model is not cached locally: {snapshot}")
    from sentence_transformers import SentenceTransformer

    print(f"Embedding only {len(queries)} development questions from the pinned local model...", flush=True)
    model = SentenceTransformer(str(snapshot), local_files_only=True)
    prefix = cfg["embedding"]["query_prefix"] or ""
    vectors = _encode(model, [prefix + text for text in queries.text], cfg)
    device = str(model.device)
    del model
    check_vectors("Development questions", vectors, queries.question_id.tolist(), queries.question_id.tolist())
    if vectors.shape[1] != emb["passage_vectors"].shape[1] or vectors.dtype != np.float32:
        raise ValueError("Development and passage embeddings differ in dimensions/dtype")
    departments = org["departments"].department_id.to_numpy()
    workload = build_workload(emb["passage_ids"], queries.question_id.tolist(), departments, qrels, org["users"])
    validate_organization(departments, org["roles"], org["users"], workload,
                          len(emb["passage_ids"]), cfg["organization"]["n_departments"])
    print(f"Computing development exact reference for {len(workload)} eligible pairs...", flush=True)
    with single_thread(cfg):
        rows, scores = development_reference(cfg, emb, org, workload, vectors, queries.question_id.tolist())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    np.save(folder / "question_vectors.npy", vectors)
    write_json(folder / "question_ids.json", queries.question_id.tolist())
    workload.to_csv(folder / "workload.csv", index=False)
    np.savez_compressed(folder / "reference.npz", passage_rows=rows, scores=scores,
                        workload_ids=workload.workload_id.to_numpy())
    for name, pairs in (("dev", workload), ("test", org["workload"])):
        sample_timing_pairs(pairs, cfg["postfilter"]["timing_pairs_per_stratum"], cfg["seed"]).to_csv(
            folder / f"timing_sample_{name}.csv", index=False)
    assert_protected(cfg, before)
    names = ("question_vectors.npy", "question_ids.json", "workload.csv", "reference.npz",
             "timing_sample_dev.csv", "timing_sample_test.csv")
    manifest(folder, input_signature(cfg), names, n_questions=len(queries), n_pairs=len(workload),
             model_revision=cfg["postfilter"]["model_revision"], device=device,
             model_weights_sha256=file_hash(snapshot / "model.safetensors"),
             original_artifacts_unchanged=True)
    print(f"Prepared {len(workload)} development pairs; original test artifacts are unchanged.", flush=True)


def ensure_index(cfg, signature, force=False):
    folder = benchmark_dir(cfg) / "shared"
    if (folder / "meta.json").exists() and not force:
        checked_manifest(folder, signature)
        return
    emb = load_embeddings(cfg)
    print("Building the shared seeded HNSW index (one CPU thread)...", flush=True)
    index, seconds = build_hnsw(emb["passage_vectors"], cfg["postfilter"], cfg["seed"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    faiss.write_index(index, str(folder / "shared.faiss"))
    manifest(folder, signature, ["shared.faiss"], build_seconds=seconds,
             serialized_bytes=(folder / "shared.faiss").stat().st_size,
             n_passages=index.ntotal, dimensions=index.d, python=platform.python_version())
    print(f"Shared index built in {seconds:.1f}s.", flush=True)


def stage_inputs(cfg, split, signature):
    root = benchmark_dir(cfg)
    result = {"base": signature, "split": split,
              "prepared_meta_sha256": file_hash(root / "prepared" / "meta.json"),
              "shared_meta_sha256": file_hash(root / "shared" / "meta.json")}
    if split == "test":
        result["selection_sha256"] = file_hash(root / "selection.json")
    return result


def require_selection(cfg, signature):
    root = benchmark_dir(cfg)
    path = root / "selection.json"
    if not path.exists():
        raise ValueError("Test evaluation requires frozen development selection; run --stage dev first")
    selection = read_json(path)
    expected = {"base": signature, "development_meta_sha256": file_hash(root / "dev" / "meta.json")}
    if selection.get("inputs") != expected:
        raise ValueError("Stale development selection; run --stage dev --force before testing")
    dev = checked_manifest(root / "dev", stage_inputs(cfg, "dev", signature))
    summaries = read_json(root / "dev" / "summaries.json")
    choice = select_configuration(summaries, cfg["postfilter"]["overlap_target"])
    if any(selection.get(key) != value for key, value in choice.items()):
        raise ValueError("Development selection does not match saved development outcomes")
    for name in dev["configuration_names"]:
        checked_manifest(root / "dev" / name,
                         {"stage": stage_inputs(cfg, "dev", signature),
                          "configuration": next(c for c in configurations(cfg) if c["name"] == name)})
    return selection


def load_context(cfg, split, signature):
    root = benchmark_dir(cfg)
    checked_manifest(root / "prepared", signature)
    original, emb = load_reference(cfg), load_embeddings(cfg)
    org = original["organization"]
    if split == "dev":
        workload = pd.read_csv(root / "prepared" / "workload.csv", dtype={"question_id": str, "user_id": str})
        vectors = np.load(root / "prepared" / "question_vectors.npy")
        ids = read_json(root / "prepared" / "question_ids.json")
        with np.load(root / "prepared" / "reference.npz", allow_pickle=False) as arrays:
            rows = arrays["passage_rows"].copy()
            if not np.array_equal(arrays["workload_ids"], workload.workload_id.to_numpy()):
                raise ValueError("Development reference/workload alignment changed")
    else:
        workload, vectors, ids = org["workload"], emb["question_vectors"], emb["question_ids"]
        rows = original["topk"]["passage_rows"]
    if not np.array_equal(workload.workload_id.to_numpy(), np.arange(len(workload))):
        raise ValueError("Workload IDs must be contiguous")
    labels_cfg = deepcopy(cfg)
    labels_cfg["dataset"]["split"] = cfg["postfilter"]["development_split"] if split == "dev" else cfg["dataset"]["split"]
    qrels = load_qrels(labels_cfg)
    passage_rows = {pid: row for row, pid in enumerate(emb["passage_ids"])}
    relevant = {qid: [(pid, passage_rows[pid]) for pid in group.passage_id]
                for qid, group in qrels.groupby("question_id")}
    sample = pd.read_csv(root / "prepared" / f"timing_sample_{split}.csv",
                         dtype={"question_id": str, "user_id": str})
    return {"emb": emb, "org": org, "workload": workload, "vectors": vectors,
            "ids": ids, "reference_rows": rows, "relevant": relevant,
            "sample": sample, "masks": masks_for(org)}


def sweep(cfg, split, force=False):
    signature = input_signature(cfg)
    root, folder = benchmark_dir(cfg), benchmark_dir(cfg) / split
    # Check the selection BEFORE loading test strategy outcomes or executing test searches.
    selection = require_selection(cfg, signature) if split == "test" else None
    inputs = stage_inputs(cfg, split, signature)
    writable(folder, force)
    grid = configurations(cfg)
    for configuration in grid:
        writable(folder / configuration["name"], force)
    checked_manifest(root / "shared", signature)
    context = load_context(cfg, split, signature)
    index = faiss.read_index(str(root / "shared" / "shared.faiss"))
    if index.ntotal != len(context["emb"]["passage_ids"]):
        raise ValueError("Shared index passage count changed")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    summaries = []
    with single_thread(cfg):
        print(f"{split}: timing exact permitted requests on {len(context['sample'])} fixed pairs...", flush=True)
        exact_timings, exact_build_seconds = measure_requests(
            index, context["emb"]["passage_vectors"], context["vectors"], context["ids"],
            context["sample"], context["masks"], cfg["postfilter"], cfg["seed"], cfg["retrieval"]["k"])
        exact_timings.to_csv(folder / "exact_timings.csv", index=False)
        for configuration in grid:
            print(f"{split}: {configuration['name']} quality and fresh-request timing...", flush=True)
            rows, scores, metrics = evaluate_quality(
                index, context["vectors"], context["ids"], context["workload"], context["reference_rows"],
                context["emb"]["passage_ids"], context["masks"], context["relevant"],
                configuration, cfg["retrieval"]["k"])
            timings, _ = measure_requests(
                index, context["emb"]["passage_vectors"], context["vectors"], context["ids"],
                context["sample"], context["masks"], cfg["postfilter"], cfg["seed"],
                cfg["retrieval"]["k"], configuration)
            summary = summarize(metrics, timings, configuration)
            target = folder / configuration["name"]
            target.mkdir(parents=True, exist_ok=True)
            (target / "meta.json").unlink(missing_ok=True)
            np.savez_compressed(target / "topk.npz", passage_rows=rows, scores=scores,
                                workload_ids=context["workload"].workload_id.to_numpy())
            metrics.to_csv(target / "metrics.csv", index=False)
            timings.to_csv(target / "timings.csv", index=False)
            write_json(target / "summary.json", summary)
            manifest(target, {"stage": inputs, "configuration": configuration},
                     ["topk.npz", "metrics.csv", "timings.csv", "summary.json"],
                     n_pairs=len(metrics), unauthorized_results=0)
            summaries.append(summary)
            print(f"  minimum level overlap={summary['minimum_level_overlap']:.4f}; "
                  f"p50={summary['p50_ms']:.3f}ms; unauthorized=0", flush=True)
    assert_protected(cfg, signature["protected_hashes"])
    if input_signature(cfg) != signature:
        raise ValueError("Benchmark inputs changed during execution")
    write_json(folder / "summaries.json", summaries)
    configuration_hashes = {c["name"]: file_hash(folder / c["name"] / "meta.json") for c in grid}
    names = ["exact_timings.csv", "summaries.json", *[f"{c['name']}/meta.json" for c in grid]]
    manifest(folder, inputs, names, configuration_names=list(configuration_hashes),
             exact_timing_index_build_seconds=exact_build_seconds,
             n_pairs=len(context["workload"]), n_timed_pairs=len(context["sample"]),
             original_artifacts_unchanged=True)
    if split == "dev":
        choice = select_configuration(summaries, cfg["postfilter"]["overlap_target"])
        selection = {**choice, "inputs": {"base": signature,
                     "development_meta_sha256": file_hash(folder / "meta.json")},
                     "frozen_utc": datetime.now(timezone.utc).isoformat()}
        write_json(root / "selection.json", selection)
        print(f"Frozen development selection: {choice['configuration']['name']}; target met={choice['target_met']}", flush=True)
    elif file_hash(root / "selection.json") != inputs["selection_sha256"]:
        raise ValueError("Frozen selection changed during test evaluation")
    from src.postfilter_report import write_report
    write_report(cfg, root, split, summaries, selection)
    print(f"{split}: completed all {len(grid)} configurations; original test artifacts unchanged.", flush=True)


def run(cfg, stage="all", force=False):
    configurations(cfg)
    if cfg["dataset"]["split"] != "test" or cfg["postfilter"]["development_split"] == "test":
        raise ValueError("Use the existing test configuration and a separate development split")
    root = benchmark_dir(cfg)
    if stage in ("prepare", "all"):
        if stage == "prepare" or force or not (root / "prepared" / "meta.json").exists():
            prepare(cfg, force)
        else:
            checked_manifest(root / "prepared", input_signature(cfg))
        ensure_index(cfg, input_signature(cfg), force)
    if stage in ("dev", "test", "all"):
        checked_manifest(root / "prepared", input_signature(cfg))
        ensure_index(cfg, input_signature(cfg), False)
    if stage in ("dev", "all"):
        sweep(cfg, "dev", force)
    if stage in ("test", "all"):
        sweep(cfg, "test", force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "dev", "test", "all"), default="all")
    parser.add_argument("--force", action="store_true", help="replace outputs of the requested stage(s)")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    run(cfg, args.stage, args.force)


if __name__ == "__main__":
    main()
