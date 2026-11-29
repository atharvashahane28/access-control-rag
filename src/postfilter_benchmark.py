"""Retrieval and measurement primitives shared by post-filtering stages.

Timings are sequential individual requests, not batched/cached searches.
Request order is seeded and blocked by user to bound exact-index RAM usage.
"""
import time

import faiss
import numpy as np
import pandas as pd

from src.organization import LEVELS
from src.reference import relevance_metrics


def configurations(cfg):
    settings = cfg["postfilter"]
    k = cfg["retrieval"]["k"]
    if (k < 1 or settings["n_threads"] != 1 or settings["hnsw_m"] < 1
            or settings["ef_construction"] < 1 or settings["timing_pairs_per_stratum"] < 1
            or settings["timing_repetitions"] < 1 or settings["timing_warmups"] < 1
            or not 0 < settings["overlap_target"] <= 1):
        raise ValueError("Invalid post-filtering settings (this benchmark requires one CPU thread)")
    candidates = sorted(set(settings["candidate_counts"]))
    efforts = sorted(set(settings["ef_search_values"]))
    if any(not isinstance(v, int) or v < k for v in candidates) or any(
            not isinstance(v, int) or v < 1 for v in efforts):
        raise ValueError("Candidate counts must be integers >= k; efSearch must be positive")
    grid = [{"name": f"c{c}_ef{ef}", "candidate_count": c, "ef_search": ef}
            for c in candidates for ef in efforts if c <= ef]
    if not grid:
        raise ValueError("No valid candidate_count <= efSearch combinations")
    return grid


def build_hnsw(vectors, settings, seed):
    """Single-threaded insertion with a seeded graph RNG and stable row order."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(settings["n_threads"])
    try:
        start = time.perf_counter()
        index = faiss.IndexHNSWFlat(vectors.shape[1], settings["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.rng = faiss.RandomGenerator(seed)
        index.hnsw.efConstruction = settings["ef_construction"]
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        seconds = time.perf_counter() - start
    finally:
        faiss.omp_set_num_threads(previous)
    return index, seconds


def parameters(configuration):
    params = faiss.SearchParametersHNSW()
    params.efSearch = configuration["ef_search"]
    return params


def filter_candidates(rows, scores, allowed, k):
    """Preserve candidate order; never refill. Output -1/-inf padding explicitly."""
    rows, scores = np.asarray(rows), np.asarray(scores)
    if k < 1 or rows.ndim != 1 or rows.shape != scores.shape:
        raise ValueError("Invalid candidate array shape or k")
    if np.any(rows < -1) or np.any(rows >= len(allowed)):
        raise ValueError("Candidate passage row out of range")
    valid = rows >= 0
    if not np.isfinite(scores[valid]).all():
        raise ValueError("Candidate scores must be finite")
    permitted_positions = np.flatnonzero(valid)
    permitted_positions = permitted_positions[allowed[rows[permitted_positions]]]
    result = np.full(k, -1, dtype=np.int64)
    similarities = np.full(k, -np.inf, dtype=np.float32)
    seen = set()
    count = 0
    for position in permitted_positions:
        row = int(rows[position])
        if row in seen:
            continue
        seen.add(row)
        result[count], similarities[count] = row, scores[position]
        count += 1
        if count == k:
            break
    return result, similarities


def exact_overlap(rows, reference_rows):
    expected = set(int(r) for r in reference_rows if r >= 0)
    if not expected:
        raise ValueError("Eligible reference must contain at least one passage")
    found = set(int(r) for r in rows if r >= 0)
    return len(found & expected) / len(expected)


def sample_timing_pairs(workload, limit, seed):
    rng = np.random.default_rng(seed)
    selections = []
    for _, group in workload.groupby(["access_level", "question_type"], sort=True):
        selections.extend(rng.choice(group.workload_id.to_numpy(), min(limit, len(group)), replace=False))
    return workload[workload.workload_id.isin(selections)].sort_values("workload_id").reset_index(drop=True)


def timing_schedule(sample, seed, phases):
    """Identical randomized user blocks and within-block phase order for all methods."""
    rng = np.random.default_rng(seed)
    users = rng.permutation(sorted(sample.user_id.unique()))
    return [(user, [rng.permutation(sample.loc[sample.user_id == user, "workload_id"].to_numpy())
                    for _ in range(phases)]) for user in users]


def evaluate_quality(index, vectors, question_ids, workload, reference_rows,
                     passage_ids, allowed_masks, relevant, configuration, k):
    """Cache shared candidate searches only for this untimed quality pass."""
    params = parameters(configuration)
    candidate_scores, candidate_rows = index.search(
        np.ascontiguousarray(vectors, dtype=np.float32), configuration["candidate_count"], params=params)
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    all_rows = np.full((len(workload), k), -1, dtype=np.int64)
    all_scores = np.full((len(workload), k), -np.inf, dtype=np.float32)
    records = []
    for pair in workload.to_dict("records"):
        wid = pair["workload_id"]
        qrow = query_rows[pair["question_id"]]
        allowed = allowed_masks[pair["user_id"]]
        rows, scores = filter_candidates(candidate_rows[qrow], candidate_scores[qrow], allowed, k)
        valid_rows = rows[rows >= 0]
        if not allowed[valid_rows].all() or len(np.unique(valid_rows)) != len(valid_rows):
            raise ValueError("Unauthorized or duplicate post-filtering results")
        wanted = {pid for pid, row in relevant[pair["question_id"]] if allowed[row]}
        if len(wanted) != pair["n_relevant_permitted"]:
            raise ValueError("Workload relevance counts no longer match permissions")
        all_rows[wid], all_scores[wid] = rows, scores
        records.append({**pair, "exact_overlap": exact_overlap(rows, reference_rows[wid]),
                        **relevance_metrics([passage_ids[r] for r in valid_rows], wanted, k),
                        "n_returned": len(valid_rows), "short_result": int(len(valid_rows) < k),
                        "empty_result": int(len(valid_rows) == 0), "unauthorized_results": 0})
    return all_rows, all_scores, pd.DataFrame(records)


def measure_requests(index, passage_vectors, question_vectors, question_ids, sample,
                     allowed_masks, settings, seed, k, configuration=None):
    """Measure uncached requests. Count HNSW distances in a separate untimed pass.

    Exact indexes are built one user at a time outside measurement. Each request
    includes global row mapping, matching post-filter search/filter/mapping scope.
    FAISS and numerical thread pools are constrained by the caller.
    """
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    pair_map = {int(p["workload_id"]): p for p in sample.to_dict("records")}
    queries = {wid: np.ascontiguousarray(question_vectors[query_rows[p["question_id"]]][None, :])
               for wid, p in pair_map.items()}
    warmups, repeats = settings["timing_warmups"], settings["timing_repetitions"]
    schedule = timing_schedule(sample, seed, warmups + repeats)
    params = parameters(configuration) if configuration else None
    records = []
    build_seconds = 0.0
    for user, phases in schedule:
        allowed = allowed_masks[user]
        if configuration is None:
            start = time.perf_counter()
            allowed_rows = np.flatnonzero(allowed)
            search_index = faiss.IndexFlatIP(passage_vectors.shape[1])
            search_index.add(np.ascontiguousarray(passage_vectors[allowed_rows], dtype=np.float32))
            build_seconds += time.perf_counter() - start
        else:
            search_index = index

        def request(wid):
            if configuration is None:
                scores, local = search_index.search(queries[wid], k)
                rows = np.full(k, -1, dtype=np.int64)
                valid = local[0] >= 0
                rows[valid] = allowed_rows[local[0, valid]]
                return rows, scores[0]
            scores, rows = search_index.search(queries[wid], configuration["candidate_count"], params=params)
            return filter_candidates(rows[0], scores[0], allowed, k)

        for phase, ordered_ids in enumerate(phases):
            for wid in ordered_ids:
                wid = int(wid)
                if phase < warmups:
                    request(wid)
                    continue
                start = time.perf_counter_ns()
                rows, _ = request(wid)
                milliseconds = (time.perf_counter_ns() - start) / 1e6
                if not allowed[rows[rows >= 0]].all():
                    raise ValueError("Unauthorized timing result")
                records.append({"workload_id": wid, "user_id": user,
                                "access_level": pair_map[wid]["access_level"],
                                "question_type": pair_map[wid]["question_type"],
                                "repeat": phase - warmups, "latency_ms": milliseconds})
        counts = {}
        for wid in phases[0]:
            wid = int(wid)
            if configuration:
                faiss.cvar.hnsw_stats.reset()
                request(wid)  # instrumented count is OUTSIDE every latency interval
                counts[wid] = int(faiss.cvar.hnsw_stats.ndis)
            else:
                counts[wid] = int(allowed.sum())
        for record in records[-len(phases[0]) * repeats:]:
            record["distance_computations"] = counts[record["workload_id"]]
        if configuration is None:
            del search_index
    return pd.DataFrame(records).sort_values(["workload_id", "repeat"]), build_seconds


def latency_by_pair(timings):
    return timings.groupby("workload_id", as_index=False).agg(
        latency_ms=("latency_ms", "median"), distance_computations=("distance_computations", "first"))


def summarize(metrics, timings, configuration):
    medians = latency_by_pair(timings)
    summary = {**configuration, "n_pairs": len(metrics), "n_timed_pairs": len(medians),
               "p50_ms": float(medians.latency_ms.median()),
               "p95_ms": float(medians.latency_ms.quantile(.95)),
               "distance_computations_mean": float(medians.distance_computations.mean()), "levels": {}}
    for level in LEVELS:
        group = metrics[metrics.access_level == level]
        if group.empty:
            raise ValueError(f"Missing access level in benchmark: {level}")
        timing = medians[medians.workload_id.isin(group.workload_id)]
        summary["levels"][level] = {
            "n_pairs": len(group), "exact_overlap": float(group.exact_overlap.mean()),
            "relevance_recall": float(group.relevance_recall.mean()),
            "relevant_hit": float(group.relevant_hit.mean()), "ndcg": float(group.ndcg.mean()),
            "mean_returned": float(group.n_returned.mean()), "short_rate": float(group.short_result.mean()),
            "empty_rate": float(group.empty_result.mean()), "p50_ms": float(timing.latency_ms.median()),
            "p95_ms": float(timing.latency_ms.quantile(.95))}
    summary["minimum_level_overlap"] = min(s["exact_overlap"] for s in summary["levels"].values())
    summary["unauthorized_results"] = int(metrics.unauthorized_results.sum())
    return summary


def select_configuration(summaries, target):
    eligible = [s for s in summaries if s["minimum_level_overlap"] >= target]
    if eligible:
        winner = min(eligible, key=lambda s: (s["p50_ms"], s["candidate_count"], s["ef_search"]))
    else:
        winner = min(summaries, key=lambda s: (-s["minimum_level_overlap"], s["p50_ms"],
                                              s["candidate_count"], s["ef_search"]))
    return {"configuration": {key: winner[key] for key in ("name", "candidate_count", "ef_search")},
            "target": target, "target_met": bool(eligible),
            "development_minimum_level_overlap": winner["minimum_level_overlap"],
            "development_p50_ms": winner["p50_ms"]}
