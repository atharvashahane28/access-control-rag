"""Per-role HNSW indexes: python -m src.per_role --stage {build,dev,test,memory,report} [--force].

Each role gets its own index of only the passages it may see. Run build first, then
dev, then test: test refuses to start until dev has frozen a setting. memory only
needs build. report needs dev and memory, and can be repeated safely. Large outputs
go to data/benchmarks/per_role/<model>/, small reports to results/per_role_*; the
shared checkpoint files are only read.
"""
import argparse
import os
from pathlib import Path
import time

import faiss
import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.embed import load_embeddings
from src.organization import LEVELS, file_hash, load_organization, write_json
from src.postfilter import (assert_protected, benchmark_dir as postfilter_dir, checked_manifest,
                            input_signature as postfilter_signature, load_context, manifest,
                            protected_hashes, read_json, single_thread, writable)
from src.postfilter_benchmark import (build_hnsw, exact_overlap, parameters, summarize,
                                      timing_schedule)
from src.postfilter_report import aggregate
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


def configurations(cfg, strategy="per_role"):
    """One configuration per efSearch value, the only setting that varies."""
    efforts = sorted(set(cfg[strategy]["ef_search_values"]))
    if not efforts or any(not isinstance(v, int) or v < cfg["retrieval"]["k"] for v in efforts):
        raise ValueError(f"{strategy} efSearch values must be integers >= k")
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


def quality_record(pair, rows, reference_rows, passage_ids, allowed, relevant, k):
    """Accuracy of one question-user pair, with the same columns as post-filtering."""
    valid_rows = rows[rows >= 0]
    if not allowed[valid_rows].all() or len(np.unique(valid_rows)) != len(valid_rows):
        raise ValueError("Unauthorized or duplicate results")
    wanted = {pid for pid, row in relevant[pair["question_id"]] if allowed[row]}
    if len(wanted) != pair["n_relevant_permitted"]:
        raise ValueError("Workload relevance counts no longer match permissions")
    return {**pair, "exact_overlap": exact_overlap(rows, reference_rows[pair["workload_id"]]),
            **relevance_metrics([passage_ids[r] for r in valid_rows], wanted, k),
            "n_returned": len(valid_rows), "short_result": int(len(valid_rows) < k),
            "empty_result": int(len(valid_rows) == 0), "unauthorized_results": 0}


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
        all_rows[wid], all_scores[wid] = rows, scores
        records.append(quality_record(pair, rows, reference_rows, passage_ids, allowed, relevant, k))
    return all_rows, all_scores, pd.DataFrame(records)


def time_requests(search_for, question_vectors, question_ids, sample, allowed_masks, settings, seed):
    """Time single requests in the same order and with the same repeats as post-filtering.

    `search_for(user_id)` prepares a user (untimed) and returns the function that is
    timed: question vector in, (rows, scores) out. Distance computations are counted
    in a separate untimed pass. The caller limits the CPU threads.
    """
    query_rows = {qid: row for row, qid in enumerate(question_ids)}
    pairs = {int(pair["workload_id"]): pair for pair in sample.to_dict("records")}
    warmups, repeats = settings["timing_warmups"], settings["timing_repetitions"]
    records = []
    for user_id, phases in timing_schedule(sample, seed, warmups + repeats):
        search, allowed = search_for(user_id), allowed_masks[user_id]

        def request(wid):
            return search(question_vectors[query_rows[pairs[wid]["question_id"]]])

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


def measure_requests(role_indexes, question_vectors, question_ids, sample, allowed_masks,
                     users, settings, seed, k, configuration):
    """Time per-role requests: each one searches all of the user's role indexes and merges them."""
    user_map = {user["user_id"]: user for user in users}

    def search_for(user_id):
        return lambda query: search_user(role_indexes, user_map[user_id], query, k, configuration)

    return time_requests(search_for, question_vectors, question_ids, sample, allowed_masks, settings, seed)


def benchmark_dir(cfg, strategy="per_role"):
    return cfg["paths"]["data_dir"] / "benchmarks" / strategy / cfg["embedding"]["model"].split("/")[-1]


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


def select_configuration(summaries, target):
    """Same rule as post-filtering: the fastest setting that reaches the overlap target
    at every access level, or the most accurate setting if none does."""
    eligible = [s for s in summaries if s["minimum_level_overlap"] >= target]
    if eligible:
        winner = min(eligible, key=lambda s: (s["p50_ms"], s["ef_search"]))
    else:
        winner = min(summaries, key=lambda s: (-s["minimum_level_overlap"], s["p50_ms"], s["ef_search"]))
    return {"configuration": {key: winner[key] for key in ("name", "ef_search")},
            "target": target, "target_met": bool(eligible),
            "development_minimum_level_overlap": winner["minimum_level_overlap"],
            "development_p50_ms": winner["p50_ms"]}


def stage_inputs(cfg, split, base, strategy="per_role"):
    """Everything one split's results depend on, including the index the strategy searches."""
    root = benchmark_dir(cfg, strategy)
    if strategy == "per_role":
        index = {"indexes_meta_sha256": file_hash(root / "indexes" / "meta.json")}
    else:
        index = {"shared_meta_sha256": file_hash(postfilter_dir(cfg) / "shared" / "meta.json")}
    inputs = {"base": base, strategy: cfg[strategy], "split": split, **index,
              "prepared_meta_sha256": file_hash(postfilter_dir(cfg) / "prepared" / "meta.json")}
    if split == "test":
        inputs["selection_sha256"] = file_hash(root / "selection.json")
    return inputs


def require_selection(cfg, base, strategy="per_role"):
    """Refuse to touch test unless the frozen setting still matches the development results."""
    root = benchmark_dir(cfg, strategy)
    if not (root / "selection.json").exists():
        raise ValueError("Test needs a frozen development selection; run --stage dev first")
    checked_manifest(root / "dev", stage_inputs(cfg, "dev", base, strategy))
    selection = read_json(root / "selection.json")
    choice = select_configuration(read_json(root / "dev" / "summaries.json"),
                                  cfg["postfilter"]["overlap_target"])
    if (selection["development_meta_sha256"] != file_hash(root / "dev" / "meta.json")
            or any(selection[key] != value for key, value in choice.items())):
        raise ValueError("Frozen selection does not match the development results")


def run_split(cfg, split, strategy, prepare, force=False):
    """Measure accuracy and speed for every setting of a strategy on one split.

    `prepare(context, base)` loads the strategy's index and returns a function that
    measures one setting: configuration in, (rows, scores, metrics, timings) out.
    """
    root = benchmark_dir(cfg, strategy)
    folder = root / split
    writable(folder, force)
    base = postfilter_signature(cfg)
    if split == "test":
        require_selection(cfg, base, strategy)
    inputs = stage_inputs(cfg, split, base, strategy)
    context = load_context(cfg, split, base)
    measure = prepare(context, base)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    if split == "dev":
        (root / "selection.json").unlink(missing_ok=True)
    summaries, names = [], ["summaries.json"]
    with single_thread(cfg):
        for configuration in configurations(cfg, strategy):
            print(f"{split}: {configuration['name']} accuracy and timing...", flush=True)
            rows, scores, metrics, timings = measure(configuration)
            summary = summarize(metrics, timings, configuration)
            target = folder / configuration["name"]
            target.mkdir(exist_ok=True)
            np.savez_compressed(target / "topk.npz", passage_rows=rows, scores=scores,
                                workload_ids=context["workload"].workload_id.to_numpy())
            metrics.to_csv(target / "metrics.csv", index=False)
            timings.to_csv(target / "timings.csv", index=False)
            names += [f"{configuration['name']}/{name}" for name in ("topk.npz", "metrics.csv", "timings.csv")]
            summaries.append(summary)
            print(f"  minimum level overlap={summary['minimum_level_overlap']:.4f}; "
                  f"p50={summary['p50_ms']:.3f}ms; unauthorized=0", flush=True)
    assert_protected(cfg, base["protected_hashes"])
    if stage_inputs(cfg, split, base, strategy) != inputs:
        raise ValueError("Benchmark inputs changed during the run")
    write_json(folder / "summaries.json", summaries)
    manifest(folder, inputs, names, n_pairs=len(context["workload"]), n_timed_pairs=len(context["sample"]),
             unauthorized_results=0)
    if split == "dev":
        choice = select_configuration(summaries, cfg["postfilter"]["overlap_target"])
        write_json(root / "selection.json",
                   {**choice, "development_meta_sha256": file_hash(folder / "meta.json")})
        print(f"Frozen setting: {choice['configuration']['name']}; target met={choice['target_met']}", flush=True)


def sweep(cfg, split, force=False):
    """Run the per-role experiment on one split."""
    if not (benchmark_dir(cfg) / "indexes" / "meta.json").exists():
        raise ValueError("No saved role indexes; run --stage build first")

    def prepare(context, base):
        users, k = context["org"]["users"], cfg["retrieval"]["k"]
        role_indexes = load_role_indexes(cfg, context["org"])

        def measure(configuration):
            role_results = {role_id: search_role(built, context["vectors"], k, configuration)
                            for role_id, built in role_indexes.items()}
            quality = evaluate_quality(
                role_results, context["ids"], context["workload"], context["reference_rows"],
                context["emb"]["passage_ids"], context["masks"], users, context["relevant"], k)
            timings = measure_requests(
                role_indexes, context["vectors"], context["ids"], context["sample"], context["masks"],
                users, cfg["postfilter"], cfg["seed"], k, configuration)
            return *quality, timings
        return measure

    run_split(cfg, split, "per_role", prepare, force)


def process_memory():
    """Bytes of RAM this process is using now (Linux only)."""
    status = Path("/proc/self/status")
    if not status.exists():
        raise ValueError("The memory stage reads /proc and needs Linux or WSL")
    line = next(line for line in status.read_text().splitlines() if line.startswith("VmRSS:"))
    return int(line.split()[1]) * 1024


def memory_added_by(load):
    """Return what load() returns and how much RAM the process gained."""
    before = process_memory()
    loaded = load()
    return loaded, process_memory() - before


def measure_memory(cfg, force=False):
    """Compare the RAM needed to hold the shared index and all the role indexes.

    The shared index is loaded first, before other data, and kept loaded so that
    the role indexes cannot reuse its memory.
    """
    folder = benchmark_dir(cfg) / "memory"
    writable(folder, force)
    shared_folder = postfilter_dir(cfg) / "shared"
    shared_meta = checked_manifest(shared_folder, postfilter_signature(cfg))
    shared, shared_ram = memory_added_by(lambda: faiss.read_index(str(shared_folder / "shared.faiss")))
    org = load_organization(cfg)
    role_indexes, roles_ram = memory_added_by(lambda: load_role_indexes(cfg, org))
    roles_folder = benchmark_dir(cfg) / "indexes"
    roles_meta = read_json(roles_folder / "meta.json")
    results = {
        "shared_index": {"n_passages": shared.ntotal, "ram_bytes": shared_ram,
                         "serialized_bytes": shared_meta["serialized_bytes"]},
        "role_indexes": {"n_passages": sum(built["index"].ntotal for built in role_indexes.values()),
                         "ram_bytes": roles_ram, "serialized_bytes": roles_meta["total_serialized_bytes"]}}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    manifest(folder, {"shared_meta_sha256": file_hash(shared_folder / "meta.json"),
                      "indexes_meta_sha256": file_hash(roles_folder / "meta.json")}, [], **results)
    for name, result in results.items():
        print(f"{name}: {result['n_passages']} stored passages, {result['ram_bytes'] / 2**20:.1f} MiB RAM, "
              f"{result['serialized_bytes'] / 2**20:.1f} MiB on disk", flush=True)


def plot_overlap_latency(cfg, table, selected_name, split, strategy="per_role", title="Per-role indexes"):
    """One panel per access level; each point is one efSearch value."""
    os.environ.setdefault("MPLCONFIGDIR", str(cfg["paths"]["data_dir"] / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    target = cfg["postfilter"]["overlap_target"]
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(14, 4.8), sharex=True, sharey=True)
    for ax, level in zip(axes, LEVELS):
        curve = table[table.access_level == level].sort_values("ef_search")
        ax.plot(curve.p50_ms, curve.exact_overlap, marker="o", markersize=8, linewidth=2, color="#257de0")
        chosen = curve[curve["name"] == selected_name]
        ax.scatter(chosen.p50_ms, chosen.exact_overlap, s=190, facecolors="none", edgecolors="black",
                   linewidth=1.5, zorder=4, label="Chosen on development questions")
        for point in curve.itertuples():
            ax.annotate(str(point.ef_search), (point.p50_ms, point.exact_overlap),
                        xytext=(0, -22), textcoords="offset points", ha="center", fontsize=8)
        ax.axhline(target, color="grey", linestyle=":", linewidth=1, label=f"{target:g} overlap target")
        ax.set_xscale("log")
        ax.margins(x=.18)
        ax.xaxis.set_major_locator(FixedLocator([4. ** power for power in range(-3, 4)]))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter("")
        ax.set_ylim(-.025, 1.06)  # same scale as the post-filtering plots
        ax.grid(True, alpha=.22)
        ax.set_title(f"{level.capitalize()} access")
        ax.set_xlabel("Request p50 latency (ms, log scale)")
    axes[0].set_ylabel("Exact permitted top-5 overlap")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(f"{title} ({split}): overlap with exact search versus latency", fontsize=12)
    fig.text(.5, .905, "Labels show efSearch (search effort).", ha="center", fontsize=9)
    fig.subplots_adjust(left=.065, right=.985, bottom=.23, top=.82, wspace=.1)
    fig.savefig(cfg["paths"]["results_dir"] / f"{strategy}_{split}_overlap_latency.png", dpi=180)
    plt.close(fig)


def write_report(cfg, split, selection, strategy, title, description, memory_lines):
    """Write the tables, plot and Markdown report of one finished split."""
    folder, output = benchmark_dir(cfg, strategy) / split, cfg["paths"]["results_dir"]
    output.mkdir(parents=True, exist_ok=True)
    summaries = read_json(folder / "summaries.json")
    by_level, by_category = [], []
    for summary in summaries:
        metrics = pd.read_csv(folder / summary["name"] / "metrics.csv", dtype={"question_id": str})
        timings = pd.read_csv(folder / summary["name"] / "timings.csv")
        setting = {key: summary[key] for key in ("name", "ef_search")}
        by_level.extend(aggregate(metrics, timings, setting, ["access_level"]))
        by_category.extend(aggregate(metrics, timings, setting, ["access_level", "question_type"]))
    levels, categories = pd.DataFrame(by_level), pd.DataFrame(by_category)
    levels.to_csv(output / f"{strategy}_{split}_summary.csv", index=False)
    categories.to_csv(output / f"{strategy}_{split}_categories.csv", index=False)
    name = selection["configuration"]["name"]
    chosen = next(summary for summary in summaries if summary["name"] == name)
    lines = [f"# {title}: {split}", "", description, "",
             f"Setting chosen on the development questions: **{name}**, the fastest with at least "
             f"{selection['target']:.2f} exact overlap at every access level (target met: "
             f"**{selection['target_met']}**). Test results were not used to choose it.", "",
             f"Pairs per setting: {chosen['n_pairs']:,}. Timed pairs per setting: {chosen['n_timed_pairs']}. "
             f"Forbidden passages returned: **{sum(s['unauthorized_results'] for s in summaries)}**.", "",
             "## Chosen setting by access level", "",
             "| Level | Pairs | Exact overlap | Relevance recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        s = chosen["levels"][level]
        lines.append(f"| {level} | {s['n_pairs']:,} | {s['exact_overlap']:.4f} | {s['relevance_recall']:.4f} | "
                     f"{s['relevant_hit']:.1%} | {s['ndcg']:.4f} | {s['mean_returned']:.3f} | "
                     f"{s['short_rate']:.1%} | {s['empty_rate']:.1%} | {s['p50_ms']:.3f} | {s['p95_ms']:.3f} |")
    lines += ["", "## All settings", "",
              "| Setting | Low overlap | Medium overlap | High overlap | p50 ms | p95 ms | Mean distance computations |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        overlaps = " | ".join(f"{s['levels'][level]['exact_overlap']:.4f}" for level in LEVELS)
        lines.append(f"| {s['name']} | {overlaps} | {s['p50_ms']:.3f} | {s['p95_ms']:.3f} | "
                     f"{s['distance_computations_mean']:.1f} |")
    lines += ["", "## Chosen setting by question type", "",
              "| Level | Question type | Pairs | Exact overlap | Relevance recall@5 | Short | Empty | p50 ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in categories[categories["name"] == name].itertuples():
        lines.append(f"| {s.access_level} | {s.question_type} | {s.n_pairs:,} | {s.exact_overlap:.4f} | "
                     f"{s.relevance_recall:.4f} | {s.short_rate:.1%} | {s.empty_rate:.1%} | {s.p50_ms:.3f} |")
    lines += ["", "## Memory", "", *memory_lines, "",
              "## How to read this", "",
              "- **Exact overlap** is the share of the exact permitted top 5 that was found. **Relevance recall** is the "
              "share of permitted FiQA relevance labels that was found. They measure different things.",
              "- Timing uses the post-filtering protocol: the same pairs and order, one CPU thread, "
              f"{cfg['postfilter']['timing_warmups']} warm-up and {cfg['postfilter']['timing_repetitions']} repeats. "
              "Timings from different machines must not be compared directly.",
              "- Pairs share users and questions, so they are not independent.", "",
              f"![Overlap versus latency]({strategy}_{split}_overlap_latency.png)", "",
              f"Full tables: `{strategy}_{split}_summary.csv` and `{strategy}_{split}_categories.csv`.", ""]
    plot_overlap_latency(cfg, levels, name, split, strategy, title)
    (output / f"{strategy}_{split}.md").write_text("\n".join(lines), encoding="utf-8")


def memory_row(label, memory):
    mib = 2 ** 20
    return (f"| {label} | {memory['n_passages']:,} | {memory['ram_bytes'] / mib:.1f} | "
            f"{memory['serialized_bytes'] / mib:.1f} |")


def saved_memory(cfg):
    """Load the finished RAM measurement of the shared index and the role indexes."""
    return checked_manifest(benchmark_dir(cfg) / "memory", {
        "shared_meta_sha256": file_hash(postfilter_dir(cfg) / "shared" / "meta.json"),
        "indexes_meta_sha256": file_hash(benchmark_dir(cfg) / "indexes" / "meta.json")})


def report_splits(cfg, strategy, title, description, memory_lines):
    """Rewrite a strategy's reports from saved outputs, for dev and (once finished) test."""
    root, base = benchmark_dir(cfg, strategy), postfilter_signature(cfg)
    require_selection(cfg, base, strategy)
    selection = read_json(root / "selection.json")
    for split in ("dev", "test"):
        if split == "test" and not (root / "test" / "meta.json").exists():
            print("test: not finished yet, no report written", flush=True)
            continue
        checked_manifest(root / split, stage_inputs(cfg, split, base, strategy))
        write_report(cfg, split, selection, strategy, title, description, memory_lines)
        print(f"Wrote results/{strategy}_{split}.md", flush=True)


def report(cfg):
    """Write the per-role reports."""
    indexes = checked_manifest(benchmark_dir(cfg) / "indexes", index_signature(cfg))
    memory = saved_memory(cfg)
    ratio = memory["role_indexes"]["ram_bytes"] / memory["shared_index"]["ram_bytes"]
    report_splits(
        cfg, "per_role", "Per-role indexes",
        "One HNSW index per role, holding only that role's passages. A request searches every role "
        "the user holds, merges the results, removes duplicates and keeps the best "
        f"{cfg['retrieval']['k']}.",
        ["| Indexes | Stored passages | RAM (MiB) | File size (MiB) |", "|---|---:|---:|---:|",
         memory_row("One shared index", memory["shared_index"]),
         memory_row(f"{len(indexes['roles'])} role indexes", memory["role_indexes"]), "",
         f"Role indexes use {ratio:.1f} times the RAM of the shared index, because passages are stored "
         "once for every role that may see them. "
         f"Building them took {indexes['total_build_seconds']:.1f} s in total."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build", "dev", "test", "memory", "report"), required=True)
    parser.add_argument("--force", action="store_true", help="replace this stage's own outputs")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    if args.stage == "build":
        build_all(cfg, args.force)
    elif args.stage == "memory":
        measure_memory(cfg, args.force)
    elif args.stage == "report":
        report(cfg)
    else:
        sweep(cfg, args.stage, args.force)


if __name__ == "__main__":
    main()
