"""Independent saved-output audit: python -m src.postfilter_audit.

Checks every pair/configuration; samples real references against NumPy brute force.
The audit never reselects a configuration or modifies original test artifacts.
"""
from datetime import datetime
import math

import faiss
import numpy as np
import pandas as pd

from src.config import load_config
from src.organization import write_json
from src.postfilter import (assert_protected, benchmark_dir, checked_manifest, input_signature,
                            load_context, read_json, require_selection, single_thread, stage_inputs)
from src.postfilter_benchmark import configurations, parameters


def audit_split(cfg, split):
    if not __debug__:
        raise RuntimeError("Run the audit without Python -O; its assertions are required")
    root = benchmark_dir(cfg)
    signature = input_signature(cfg)
    selection = require_selection(cfg, signature)
    inputs = stage_inputs(cfg, split, signature)
    metadata = checked_manifest(root / split, inputs)
    checked_manifest(root / "shared", signature)
    context = load_context(cfg, split, signature)
    workload, masks = context["workload"], context["masks"]
    vectors, passage_vectors = context["vectors"], context["emb"]["passage_vectors"]
    pids = context["emb"]["passage_ids"]
    qrows = {qid: row for row, qid in enumerate(context["ids"])}
    homes = {u["user_id"]: u["home_department"] for u in context["org"]["users"]}
    departments = context["org"]["departments"].department_id.to_numpy()
    sample_ids = set(context["sample"].workload_id)
    if split == "test" and datetime.fromisoformat(selection["frozen_utc"]) > datetime.fromisoformat(metadata["created_utc"]):
        raise ValueError("Test results predate the frozen development selection")
    # Stratify the independent brute-force checks by every observed level/category.
    sample = pd.concat([g.sample(n=min(3, len(g)), random_state=cfg["seed"])
                        for _, g in workload.groupby(["access_level", "question_type"])])
    for pair in sample.itertuples():
        permitted = np.flatnonzero(masks[pair.user_id])
        scores = passage_vectors[permitted] @ vectors[qrows[pair.question_id]]
        k = min(cfg["retrieval"]["k"], len(permitted))
        expected = np.sort(np.partition(scores, len(scores) - k)[-k:])[::-1]
        actual = context["reference_rows"][pair.workload_id]
        actual = actual[actual >= 0]
        np.testing.assert_allclose(passage_vectors[actual] @ vectors[qrows[pair.question_id]], expected,
                                   atol=1e-5, rtol=1e-5)
    pair_checks = 0
    candidate_checks = 0
    index = faiss.read_index(str(root / "shared" / "shared.faiss"))
    with single_thread(cfg):
        for configuration in configurations(cfg):
            folder = root / split / configuration["name"]
            checked_manifest(folder, {"stage": inputs, "configuration": configuration})
            with np.load(folder / "topk.npz", allow_pickle=False) as arrays:
                rows, scores = arrays["passage_rows"], arrays["scores"]
                np.testing.assert_array_equal(arrays["workload_ids"], workload.workload_id)
            assert rows.shape == scores.shape == (len(workload), cfg["retrieval"]["k"])
            assert np.all((rows >= -1) & (rows < len(pids)))
            assert np.isfinite(scores[rows >= 0]).all() and np.isneginf(scores[rows < 0]).all()
            assert not np.any(scores[:, :-1] < scores[:, 1:] - 1e-6)
            # A valid result may never appear after a missing slot.
            assert not np.any((rows[:, :-1] < 0) & (rows[:, 1:] >= 0))
            metrics = pd.read_csv(folder / "metrics.csv", dtype={"question_id": str})
            np.testing.assert_array_equal(metrics.workload_id, workload.workload_id)
            columns = ["question_id", "user_id", "access_level", "question_type"]
            np.testing.assert_array_equal(metrics[columns], workload[columns])
            timings = pd.read_csv(folder / "timings.csv")
            assert set(timings.workload_id) == sample_ids
            assert not timings.duplicated(["workload_id", "repeat"]).any()
            assert set(timings["repeat"]) == set(range(cfg["postfilter"]["timing_repetitions"]))
            assert np.all(timings.groupby("workload_id").size() == cfg["postfilter"]["timing_repetitions"])
            assert np.isfinite(timings.latency_ms).all() and (timings.latency_ms > 0).all()
            for user, group in workload.groupby("user_id"):
                output = rows[group.workload_id.to_numpy()]
                assert masks[user][output[output >= 0]].all()
            for pair, metric in zip(workload.itertuples(), metrics.itertuples()):
                result = rows[pair.workload_id]
                result = result[result >= 0].tolist()
                assert len(result) == len(set(result)) == metric.n_returned
                expected = set(context["reference_rows"][pair.workload_id]) - {-1}
                assert abs(metric.exact_overlap - len(set(result) & expected) / len(expected)) < 1e-12
                relevant = {pid for pid, row in context["relevant"][pair.question_id] if masks[pair.user_id][row]}
                assert len(relevant) == pair.n_relevant_permitted > 0
                relevant_departments = [departments[row] for _, row in context["relevant"][pair.question_id]
                                        if masks[pair.user_id][row]]
                home = any(d == homes[pair.user_id] for d in relevant_departments)
                cross = any(d != homes[pair.user_id] for d in relevant_departments)
                category = "mixed" if home and cross else "in_department" if home else "cross_department"
                assert pair.question_type == category
                found = [pids[row] in relevant for row in result]
                assert abs(metric.relevance_recall - sum(found) / len(relevant)) < 1e-12
                dcg = sum(1 / math.log2(rank + 2) for rank, hit in enumerate(found) if hit)
                ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), cfg["retrieval"]["k"])))
                assert abs(metric.ndcg - dcg / ideal) < 1e-12
                assert metric.relevant_hit == int(any(found))
                assert metric.short_result == int(len(result) < cfg["retrieval"]["k"])
                assert metric.empty_result == int(not result)
                assert metric.unauthorized_results == 0
                pair_checks += 1
            # Independent Python permission filtering of fresh candidates, not filter_candidates().
            for pair in sample.itertuples():
                query = vectors[qrows[pair.question_id]][None, :]
                _, candidates = index.search(query, configuration["candidate_count"], params=parameters(configuration))
                unique = dict.fromkeys(int(row) for row in candidates[0]
                                       if row >= 0 and masks[pair.user_id][row])
                expected = list(unique)[:cfg["retrieval"]["k"]]
                actual = rows[pair.workload_id]
                assert actual[actual >= 0].tolist() == expected
                np.testing.assert_allclose(scores[pair.workload_id][actual >= 0],
                    passage_vectors[actual[actual >= 0]] @ query[0], atol=1e-5, rtol=1e-5)
                candidate_checks += 1
    assert_protected(cfg, signature["protected_hashes"])
    result = {"split": split, "pairs_per_configuration": len(workload),
              "configuration_pair_checks": pair_checks,
              "independent_exact_reference_checks": len(sample),
              "independent_candidate_filter_checks": candidate_checks,
              "unauthorized_results": 0, "original_test_artifacts_unchanged": True,
              "selected_configuration": selection["configuration"]["name"]}
    write_json(root / split / "audit.json", result)
    print(result, flush=True)
    return result


def main():
    cfg = load_config()
    results = [audit_split(cfg, split) for split in ("dev", "test")]
    write_json(cfg["paths"]["results_dir"] / "postfilter_audit.json", results)


if __name__ == "__main__":
    main()
