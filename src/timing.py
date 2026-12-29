"""Time every strategy in one session: python -m src.timing --session NAME [--rounds N] [--force].
Then write its report:            python -m src.timing --session NAME --report

Speeds can only be compared if they come from the same machine and the same moment. This
script loads all indexes, then goes through every setting of every strategy, plus exact
search, for several rounds. Each round uses a new random order, so a slow moment does not
always hit the same setting. Requests, order, warm-up and repeats match the earlier runs.

Before timing, every result is compared with the saved test results. A few may differ on
another type of CPU because of rounding, so the share that matches is recorded.
Outputs go to data/benchmarks/timing/<model>/<session>/ and, for the report, results/timing_test*.
The report also writes results/retrieval_costs.csv: speed and memory of exact search and of the
operating points, in the format src.rag.analysis reads with --costs.
No earlier result is changed.
"""
import argparse
import os
import platform

import faiss
import numpy as np
import pandas as pd

from src import in_search, per_role
from src.config import load_config, set_seed
from src.embed import load_embeddings
from src.organization import LEVELS, load_organization
from src.per_role import benchmark_dir, load_role_indexes, saved_memory, time_requests
from src.postfilter import (benchmark_dir as postfilter_dir, checked_manifest, input_signature,
                            load_context, manifest, masks_for, read_json, single_thread, writable, write_json)
from src.postfilter_benchmark import configurations as postfilter_configurations
from src.postfilter_benchmark import filter_candidates, parameters


STYLES = {"postfilter": ("Post-filtering", "#257de0", "o"),
          "in_search": ("In-search filtering", "#f47230", "s"),
          "per_role": ("Per-role indexes", "#00b894", "^")}


def exact_search(vectors, masks, k):
    """Exact search over a user's permitted passages. Building the user's index is not timed."""
    def search_for(user_id):
        allowed_rows = np.flatnonzero(masks[user_id])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors[allowed_rows], dtype=np.float32))

        def search(query):
            scores, local = index.search(np.ascontiguousarray(query[None, :], dtype=np.float32), k)
            return np.where(local[0] >= 0, allowed_rows[local[0]], -1), scores[0]
        return search
    return search_for


def postfilter_search(index, masks, k, configuration):
    def search_for(user_id):
        allowed = masks[user_id]

        def search(query):
            scores, rows = index.search(np.ascontiguousarray(query[None, :], dtype=np.float32),
                                        configuration["candidate_count"], params=parameters(configuration))
            return filter_candidates(rows[0], scores[0], allowed, k)
        return search
    return search_for


def in_search_search(index, masks, k, configuration):
    def search_for(user_id):
        user_filter = in_search.permission_filter(masks[user_id])
        return lambda query: in_search.search_user(index, query, user_filter, k, configuration)
    return search_for


def per_role_search(role_indexes, users, k, configuration):
    user_map = {user["user_id"]: user for user in users}

    def search_for(user_id):
        return lambda query: per_role.search_user(role_indexes, user_map[user_id], query, k, configuration)
    return search_for


def build_methods(cfg, context, shared, role_indexes):
    """List everything to time: (strategy, setting name, search_for)."""
    masks, k = context["masks"], cfg["retrieval"]["k"]
    methods = [("exact", "exact", exact_search(context["emb"]["passage_vectors"], masks, k))]
    methods += [("postfilter", c["name"], postfilter_search(shared, masks, k, c))
                for c in postfilter_configurations(cfg)]
    methods += [("in_search", c["name"], in_search_search(shared, masks, k, c))
                for c in per_role.configurations(cfg, "in_search")]
    methods += [("per_role", c["name"], per_role_search(role_indexes, context["org"]["users"], k, c))
                for c in per_role.configurations(cfg)]
    return methods


def saved_rows(cfg, context, strategy, name):
    """Load the test results this setting returned in its own experiment."""
    if strategy == "exact":
        return context["reference_rows"]
    folder = benchmark_dir(cfg, strategy) / cfg["dataset"]["split"]
    checked_manifest(folder / name if strategy == "postfilter" else folder)
    with np.load(folder / name / "topk.npz") as saved:
        if not np.array_equal(saved["workload_ids"], context["workload"].workload_id):
            raise ValueError(f"Saved pairs do not match the test workload: {strategy} {name}")
        return saved["passage_rows"]


def matching_share(search_for, context, expected, minimum):
    """Search every timed pair once and return the share whose passages equal the saved ones."""
    query_rows = {qid: row for row, qid in enumerate(context["ids"])}
    matches = 0
    for user_id, pairs in context["sample"].groupby("user_id"):
        search, allowed = search_for(user_id), context["masks"][user_id]
        for pair in pairs.itertuples():
            rows, _ = search(context["vectors"][query_rows[pair.question_id]])
            found = rows[rows >= 0]
            if not allowed[found].all():
                raise ValueError("Unauthorized timing result")
            wanted = expected[pair.workload_id]
            matches += set(found.tolist()) == set(wanted[wanted >= 0].tolist())
    share = matches / len(context["sample"])
    if share < minimum:
        raise ValueError(f"Only {share:.1%} of results match the saved ones")
    return share


def machine():
    """Describe the machine without naming it, because reports are public."""
    model = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            model = next((line.split(":", 1)[1].strip() for line in handle
                          if line.startswith("model name")), model)
    return {"cpu": model, "logical_cpus": os.cpu_count(), "system": platform.system(),
            "python": platform.python_version(), "faiss_options": faiss.get_compile_options().strip()}


def load_session(cfg):
    """Load the test workload, all indexes and the saved results to compare with."""
    signature = input_signature(cfg)
    context = load_context(cfg, cfg["dataset"]["split"], signature)
    folder = postfilter_dir(cfg) / "shared"
    checked_manifest(folder, signature)
    methods = build_methods(cfg, context, faiss.read_index(str(folder / "shared.faiss")),
                            load_role_indexes(cfg, context["org"]))
    saved = {(strategy, name): saved_rows(cfg, context, strategy, name) for strategy, name, _ in methods}
    return signature, context, methods, saved


def session_inputs(cfg, signature, rounds):
    return {"base": signature, "timing": cfg["timing"], "rounds": rounds,
            **{strategy: cfg[strategy] for strategy in ("in_search", "per_role")}}


def run(cfg, session, rounds=None, force=False):
    """Check every setting, then time them all in turns."""
    settings = cfg["timing"]
    rounds = settings["rounds"] if rounds is None else rounds
    if rounds < 1 or not session.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Need at least one round and a simple session name")
    folder = benchmark_dir(cfg, "timing") / session
    writable(folder, force)
    signature, context, methods, saved = load_session(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)
    rng, tables, loads = np.random.default_rng(cfg["seed"]), [], []
    with single_thread(cfg):
        shares = {}
        for strategy, name, search_for in methods:
            shares[f"{strategy}/{name}"] = matching_share(
                search_for, context, saved[strategy, name], settings["min_match"])
        print(f"Results match the saved ones: lowest share {min(shares.values()):.1%}", flush=True)
        for number in range(rounds):
            loads.append(os.getloadavg()[0] if hasattr(os, "getloadavg") else None)
            for position, choice in enumerate(rng.permutation(len(methods))):
                strategy, name, search_for = methods[choice]
                table = time_requests(search_for, context["vectors"], context["ids"], context["sample"],
                                      context["masks"], cfg["postfilter"], cfg["seed"])
                if strategy == "exact":  # exact search compares every permitted passage
                    table["distance_computations"] = table.user_id.map(
                        {user_id: int(mask.sum()) for user_id, mask in context["masks"].items()})
                tables.append(table.assign(round=number, position=position, strategy=strategy, name=name))
            print(f"round {number + 1}/{rounds} done; load average at its start: {loads[-1]}", flush=True)
    pd.concat(tables).to_csv(folder / "timings.csv", index=False)
    write_json(folder / "checks.json", {"matching_share": shares, "load_average": loads, "machine": machine()})
    manifest(folder, session_inputs(cfg, signature, rounds),
             ["timings.csv", "checks.json"], n_timed_pairs=len(context["sample"]), unauthorized_results=0)
    print(f"Saved to {folder}", flush=True)


def summarize_timings(timings):
    """One row per setting. Each pair counts with its median repeat, and each round gives one
    p50; the reported value is the median round, with the fastest and slowest round beside it."""
    pairs = timings.groupby(["strategy", "name", "round", "workload_id", "access_level"], as_index=False).agg(
        latency_ms=("latency_ms", "median"), distance_computations=("distance_computations", "first"))
    setting = ["strategy", "name"]
    rounds = pairs.groupby([*setting, "round"]).latency_ms.quantile([.5, .95]).unstack()
    table = pd.DataFrame({
        "p50_ms": rounds[.5].groupby(setting).median(),
        "p50_fastest_round": rounds[.5].groupby(setting).min(),
        "p50_slowest_round": rounds[.5].groupby(setting).max(),
        "p95_ms": rounds[.95].groupby(setting).median(),
        "distance_computations_mean": pairs.groupby(setting).distance_computations.mean()})
    levels = pairs.groupby([*setting, "access_level", "round"]).latency_ms.median()
    levels = levels.groupby([*setting, "access_level"]).median().unstack()
    for level in LEVELS:
        table[f"p50_ms_{level}"] = levels[level]
    return table


def memory_needed(memory, masks, dimensions):
    """MiB each strategy keeps in RAM to serve every user, whatever the user's access level.

    Index sizes are measured. Permission filters (one bit per passage and user) and the
    exact search vectors (every user's permitted passages, as timed) are calculated.
    """
    filters = sum(len(np.packbits(mask)) for mask in masks.values())
    vector_bytes = dimensions * np.dtype(np.float32).itemsize
    shared = memory["shared_index"]["ram_bytes"] + filters
    needed = {"exact": sum(int(mask.sum()) for mask in masks.values()) * vector_bytes,
              "postfilter": shared, "in_search": shared,
              "per_role": memory["role_indexes"]["ram_bytes"]}
    return {strategy: size / 2**20 for strategy, size in needed.items()}


def cost_table(timings, points, memory_mib, session):
    """One row per source and access level. Speeds are the median round, as in the report."""
    pairs = timings.groupby(["strategy", "name", "access_level", "round", "workload_id"]).latency_ms.median()
    rounds = pairs.groupby(["strategy", "name", "access_level", "round"]).quantile([.5, .95]).unstack()
    speeds = rounds.groupby(["strategy", "name", "access_level"]).median()
    sources = [("reference", "exact", "exact"),
               *((point["name"], point["strategy"], point["name"].removeprefix(point["strategy"] + "_"))
                 for point in points)]
    return pd.DataFrame([
        {"session": session, "source": source, "access_level": level,
         "p50_ms": speeds.loc[(strategy, name, level), .5], "p95_ms": speeds.loc[(strategy, name, level), .95],
         "memory_mib": memory_mib[strategy]}
        for source, strategy, name in sources for level in LEVELS])


def write_costs(cfg, timings, session):
    masks = masks_for(load_organization(cfg))
    dimensions = load_embeddings(cfg)["passage_vectors"].shape[1]
    points = read_json(cfg["paths"]["results_dir"] / "operating_points.json")
    costs = cost_table(timings, points, memory_needed(saved_memory(cfg), masks, dimensions), session)
    costs.to_csv(cfg["paths"]["results_dir"] / "retrieval_costs.csv", index=False, float_format="%.4f")


def add_overlap(cfg, table):
    """Add the exact overlap of each setting, as measured on the full test set."""
    for strategy, name in table.index:
        if strategy == "exact":
            overlaps = dict.fromkeys(LEVELS, 1.0)
        else:
            summaries = read_json(benchmark_dir(cfg, strategy) / cfg["dataset"]["split"] / "summaries.json")
            summary = next(summary for summary in summaries if summary["name"] == name)
            overlaps = {level: summary["levels"][level]["exact_overlap"] for level in LEVELS}
        for level in LEVELS:
            table.loc[(strategy, name), f"overlap_{level}"] = overlaps[level]
    return table


def plot(cfg, table, path):
    """Overlap against latency, one panel per access level. Lines join the best settings."""
    os.environ.setdefault("MPLCONFIGDIR", str(cfg["paths"]["data_dir"] / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    fig, axes = plt.subplots(1, len(LEVELS), figsize=(14, 5), sharex=True, sharey=True)
    for ax, level in zip(axes, LEVELS):
        for strategy, (label, colour, marker) in STYLES.items():
            points = table.loc[strategy].sort_values([f"p50_ms_{level}", f"overlap_{level}"])
            speed, overlap = points[f"p50_ms_{level}"], points[f"overlap_{level}"]
            best = overlap > overlap.cummax().shift(fill_value=-1)  # better than everything faster
            ax.plot(speed[best], overlap[best], color=colour, linewidth=2)
            ax.scatter(speed, overlap, color=colour, marker=marker, s=60, edgecolors="white", zorder=3, label=label)
        ax.axvline(table.loc[("exact", "exact"), f"p50_ms_{level}"], color="#555555", linestyle="--",
                   linewidth=1.5, label="Exact search (overlap 1)")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([4. ** power for power in range(-4, 4)]))
        ax.xaxis.set_major_formatter("{x:.3g}")
        ax.xaxis.set_minor_formatter("")
        ax.grid(True, alpha=.22)
        ax.set_title(f"{level.capitalize()} access")
        ax.set_xlabel("Request p50 latency (ms, log scale)")
    axes[0].set_ylabel("Exact permitted top-5 overlap")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Overlap with exact search versus latency, all strategies timed together (test)", fontsize=12)
    fig.subplots_adjust(left=.065, right=.985, bottom=.21, top=.86, wspace=.08)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(cfg, session):
    """Write the table, plot and Markdown report of one finished session."""
    folder, output = benchmark_dir(cfg, "timing") / session, cfg["paths"]["results_dir"]
    meta = checked_manifest(folder)
    checked_manifest(folder, session_inputs(cfg, input_signature(cfg), meta["inputs"]["rounds"]))
    checks = read_json(folder / "checks.json")
    timings = pd.read_csv(folder / "timings.csv")
    table = add_overlap(cfg, summarize_timings(timings))
    order = [("exact", "exact"), *((strategy, name) for strategy in STYLES
                                   for name in table.loc[strategy].sort_values("p50_ms").index)]
    table = table.loc[order]
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "timing_test_summary.csv")
    write_costs(cfg, timings, session)
    plot(cfg, table, output / "timing_test_overlap_latency.png")
    machine_info, post = checks["machine"], cfg["postfilter"]
    lines = ["# Shared timing run: test", "",
             "All strategies and exact search, timed in turns in one session on one machine. "
             "Use these numbers, not the separate reports, to compare speed.", "",
             f"- **CPU:** {machine_info['cpu']}, one thread. FAISS options: {machine_info['faiss_options']}.",
             f"- **Protocol:** {meta['inputs']['rounds']} rounds in random order; {meta['n_timed_pairs']} pairs per "
             f"setting; per round {post['timing_warmups']} warm-up and {post['timing_repetitions']} timed repeats.",
             f"- **Check:** at least {min(checks['matching_share'].values()):.1%} of each setting's results equal the "
             f"saved ones. Forbidden passages returned: {meta['unauthorized_results']}.", "",
             "| Strategy | Setting | Overlap low / med / high | p50 ms low / med / high | p50 ms, all pairs "
             "(fastest to slowest round) | p95 ms | Mean distance computations |",
             "|---|---|---|---|---|---:|---:|"]
    for (strategy, name), row in table.iterrows():
        label = STYLES[strategy][0] if strategy in STYLES else "Exact search"
        overlap = " / ".join(f"{row[f'overlap_{level}']:.3f}" for level in LEVELS)
        speed = " / ".join(f"{row[f'p50_ms_{level}']:.2f}" for level in LEVELS)
        lines.append(f"| {label} | {name if strategy in STYLES else ''} | {overlap} | {speed} | {row.p50_ms:.2f} "
                     f"({row.p50_fastest_round:.2f} to {row.p50_slowest_round:.2f}) | {row.p95_ms:.2f} | "
                     f"{row.distance_computations_mean:,.0f} |")
    lines += ["", "## How to read this", "",
              "- **Overlap** is the share of the exact permitted top 5 found on the full test set. Latency comes "
              "from the timed pairs, which are balanced over access level and question type.",
              "- **Setting:** `c` is the number of post-filtering candidates, `ef` is efSearch (search effort).",
              "- Each value is the median round. If the ranges of two settings overlap, treat them as equally fast.",
              "- **Exact search** scans only the user's permitted passages, using an index built beforehand for "
              "each user. Building it is not timed.",
              "- Times cover the search, filtering and merging of one request, not embedding the question.", "",
              "![Overlap versus latency](timing_test_overlap_latency.png)", "",
              "Lines join the settings that no faster setting of the same strategy beats. "
              "Full table: `timing_test_summary.csv`.", ""]
    (output / "timing_test.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/timing_test.md and results/retrieval_costs.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="name of the output folder, for example trial")
    parser.add_argument("--rounds", type=int, help="override the number of rounds in the config")
    parser.add_argument("--force", action="store_true", help="replace this session's own outputs")
    parser.add_argument("--report", action="store_true", help="write the report of a finished session")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    if args.report:
        report(cfg, args.session)
    else:
        run(cfg, args.session, args.rounds, args.force)


if __name__ == "__main__":
    main()
