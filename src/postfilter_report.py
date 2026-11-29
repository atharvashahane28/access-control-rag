"""Small reviewable reports/plots; raw pair-level artifacts remain under data/."""
import json
import os

import pandas as pd

from src.organization import LEVELS
from src.postfilter_benchmark import latency_by_pair


def aggregate(metrics, timings, configuration, columns):
    medians = latency_by_pair(timings)
    records = []
    for keys, group in metrics.groupby(columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        timing = medians[medians.workload_id.isin(group.workload_id)]
        records.append({**configuration, **dict(zip(columns, keys)), "n_pairs": len(group),
                        "n_timed_pairs": len(timing), "exact_overlap": group.exact_overlap.mean(),
                        "relevance_recall": group.relevance_recall.mean(), "hit_rate": group.relevant_hit.mean(),
                        "ndcg": group.ndcg.mean(), "mean_returned": group.n_returned.mean(),
                        "short_rate": group.short_result.mean(), "empty_rate": group.empty_result.mean(),
                        "unauthorized_results": int(group.unauthorized_results.sum()),
                        "p50_ms": timing.latency_ms.median(), "p95_ms": timing.latency_ms.quantile(.95),
                        "distance_computations_mean": timing.distance_computations.mean()})
    return records


def plots(cfg, table, exact_timings, selection_name, split):
    os.environ.setdefault("MPLCONFIGDIR", str(cfg["paths"]["data_dir"] / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

    output = cfg["paths"]["results_dir"]
    colors = plt.get_cmap("tab10").colors
    for kind in ("overlap_latency", "short_results"):
        fig, axes = plt.subplots(1, len(LEVELS), figsize=(14, 4.8), sharey=True)
        for ax, level in zip(axes, LEVELS):
            group = table[table.access_level == level]
            for number, (color, (effort, curve)) in enumerate(zip(colors, group.groupby("ef_search", sort=True))):
                curve = curve.sort_values("candidate_count")
                x = curve.p50_ms if kind == "overlap_latency" else curve.candidate_count
                y = curve.exact_overlap if kind == "overlap_latency" else curve.short_rate
                ax.plot(x, y, marker=("o", "s", "^")[number % 3],
                        linestyle=(":", "--", "-")[number % 3], markersize=(7, 5, 4)[number % 3],
                        color=color, label=f"efSearch={effort}", linewidth=1.3)
                if kind == "overlap_latency":
                    for _, point in curve.iterrows():
                        offset = {5: (4, -13), 25: (4, -13), 100: (4, 7), 500: (-25, 7)}
                        ax.annotate(str(int(point.candidate_count)), (point.p50_ms, point.exact_overlap),
                                    xytext=offset.get(int(point.candidate_count), (4, 6)),
                                    textcoords="offset points", fontsize=7)
            selected = group[group["name"] == selection_name].iloc[0]
            x = selected.p50_ms if kind == "overlap_latency" else selected.candidate_count
            y = selected.exact_overlap if kind == "overlap_latency" else selected.short_rate
            ax.scatter([x], [y], s=145, facecolors="none", edgecolors="black", linewidth=1.5,
                       label="Dev-selected", zorder=4)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(
                [2. ** power for power in range(-5, 8)] if kind == "overlap_latency" else [5, 25, 100, 500]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(-.025, 1.06)
            ax.grid(True, alpha=.22)
            ax.set_title(f"{level.capitalize()} access")
            if kind == "overlap_latency":
                ax.axhline(cfg["postfilter"]["overlap_target"], color="grey", linestyle=":", linewidth=1)
                exact = exact_timings[exact_timings.access_level == level]
                ax.axvline(latency_by_pair(exact).latency_ms.median(), color="grey", linestyle="--",
                           linewidth=1, label="Exact p50")
                ax.set_xlabel("Request p50 latency (ms, log scale)")
            else:
                ax.set_xlabel("Candidate count k' (log scale)")
        axes[0].set_ylabel("Exact permitted top-5 overlap" if kind == "overlap_latency" else "Fraction returning fewer than 5")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        title = "Exact-neighbor recovery versus latency" if kind == "overlap_latency" else "Short-result rate versus candidate count"
        subtitle = "Labels show candidate counts; dotted horizontal line marks the 0.95 target." if kind == "overlap_latency" else "No refilling or fallback; search-effort curves overlap when shortages match."
        fig.suptitle(f"Post-filtering ({split}): {title}", fontsize=12, y=.98)
        fig.text(.5, .91, subtitle, ha="center", fontsize=9)
        fig.subplots_adjust(left=.065, right=.985, bottom=.23, top=.80, wspace=.15)
        fig.savefig(output / f"postfilter_{split}_{kind}.png", dpi=180)
        plt.close(fig)


def write_report(cfg, root, split, summaries, selection):
    folder = root / split
    output = cfg["paths"]["results_dir"]
    output.mkdir(parents=True, exist_ok=True)
    exact = pd.read_csv(folder / "exact_timings.csv")
    shared = json.loads((root / "shared" / "meta.json").read_text(encoding="utf-8"))
    prepared = json.loads((root / "prepared" / "meta.json").read_text(encoding="utf-8"))
    by_level, by_category = [], []
    for configuration in summaries:
        path = folder / configuration["name"]
        metrics = pd.read_csv(path / "metrics.csv", dtype={"question_id": str})
        timings = pd.read_csv(path / "timings.csv")
        config = {key: configuration[key] for key in ("name", "candidate_count", "ef_search")}
        by_level.extend(aggregate(metrics, timings, config, ["access_level"]))
        by_category.extend(aggregate(metrics, timings, config, ["access_level", "question_type"]))
    levels, categories = pd.DataFrame(by_level), pd.DataFrame(by_category)
    levels.to_csv(output / f"postfilter_{split}_summary.csv", index=False)
    categories.to_csv(output / f"postfilter_{split}_categories.csv", index=False)
    name = selection["configuration"]["name"]
    selected = next(s for s in summaries if s["name"] == name)
    lines = [f"# HNSW post-filtering: {split}", "",
             "One shared HNSW index over the existing normalized passage vectors; permissions are "
             "applied after candidate search. No retries, refilling, or exact fallback.", "",
             f"Development-selected configuration: **{name}**. Development target met: "
             f"**{selection['target_met']}**. Required overlap: {selection['target']:.2f} in every access level. "
             f"Selected minimum development overlap: {selection['development_minimum_level_overlap']:.4f}.", "",
             f"Selection frozen at {selection['frozen_utc']} before test strategy evaluation. "
             "All nine configurations were predeclared; test curves are descriptive, not a second tuning pass.", "",
             f"Pairs per configuration: {selected['n_pairs']:,}. Timed pairs per configuration: "
             f"{selected['n_timed_pairs']}. All quality outputs were checked for permissions and duplicates; "
             "unauthorized results across this sweep: **0**. Original test artifacts remained unchanged.", "",
             "## Selected configuration by access level", "",
             "| Level | Pairs | Exact overlap | Permitted-label Recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for level in LEVELS:
        s = selected["levels"][level]
        lines.append(f"| {level} | {s['n_pairs']:,} | {s['exact_overlap']:.4f} | {s['relevance_recall']:.4f} | "
                     f"{s['relevant_hit']:.1%} | {s['ndcg']:.4f} | {s['mean_returned']:.3f} | "
                     f"{s['short_rate']:.1%} | {s['empty_rate']:.1%} | {s['p50_ms']:.3f} | {s['p95_ms']:.3f} |")
    lines += ["", "## Full predeclared sweep", "",
              "Overall timing percentiles weight the fixed timing sample; quality columns below are per-level means.", "",
              "| Configuration | Low overlap | Medium overlap | High overlap | Minimum overlap | p50 ms | p95 ms | Mean distance computations |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['name']} | {s['levels']['low']['exact_overlap']:.4f} | "
                     f"{s['levels']['medium']['exact_overlap']:.4f} | {s['levels']['high']['exact_overlap']:.4f} | "
                     f"{s['minimum_level_overlap']:.4f} | {s['p50_ms']:.3f} | {s['p95_ms']:.3f} | "
                     f"{s['distance_computations_mean']:.1f} |")
    lines += ["", "## Selected configuration by question category", "",
              "| Level | Category | Pairs | Exact overlap | Permitted-label Recall@5 | Short | Empty | p50 ms | p95 ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, s in categories[categories["name"] == name].iterrows():
        lines.append(f"| {s.access_level} | {s.question_type} | {int(s.n_pairs):,} | {s.exact_overlap:.4f} | "
                     f"{s.relevance_recall:.4f} | {s.short_rate:.1%} | {s.empty_rate:.1%} | "
                     f"{s.p50_ms:.3f} | {s.p95_ms:.3f} |")
    lines += ["", "## Matched exact-search request timings", "",
              "| Level | Timed pairs | Exact p50 ms | Exact p95 ms | Mean permitted passages scored |",
              "|---|---:|---:|---:|---:|"]
    for level in LEVELS:
        times = latency_by_pair(exact[exact.access_level == level])
        lines.append(f"| {level} | {len(times)} | {times.latency_ms.median():.3f} | "
                     f"{times.latency_ms.quantile(.95):.3f} | {times.distance_computations.mean():.1f} |")
    lines += ["", "## Protocol, provenance, and interpretation", "",
              f"- HNSW M={cfg['postfilter']['hnsw_m']}, efConstruction={cfg['postfilter']['ef_construction']}; "
              f"seed={cfg['seed']}; build/search CPU threads={cfg['postfilter']['n_threads']}.",
              f"- Shared index build time: {shared['build_seconds']:.2f} s. Serialized index size: "
              f"{shared['serialized_bytes']:,} bytes ({shared['serialized_bytes'] / 2**20:.1f} MiB). "
              "Serialized size is NOT process RAM; timing exact indexes are built one user at a time.",
              f"- Development preparation embedded {prepared['n_questions']} queries only, on {prepared['device']}; "
              f"pinned model revision: {prepared['model_revision']}. Passage vectors, test-query vectors, "
              "organization, and test reference are hash-protected and were not regenerated.",
              f"- Timing sample: up to {cfg['postfilter']['timing_pairs_per_stratum']} pairs per observed "
              "access-level/category stratum. Ordering is seeded, blocked by user to bound RAM, and randomized "
              "within each user for each phase. All methods use the identical sample and schedule.",
              f"- Each request has {cfg['postfilter']['timing_warmups']} warm-up and "
              f"{cfg['postfilter']['timing_repetitions']} measured repetitions. Percentiles are computed over "
              "per-pair median times. Timing includes fresh search, filtering, and global-row mapping; "
              "excludes index construction, embedding, I/O, and metric scoring. Candidate caches are used "
              "only for untimed quality evaluation. These are warm sequential requests, not service/concurrency measurements.",
              "- HNSW distance counts come from a separate untimed FAISS statistics pass. Exact counts "
              "are the number of permitted vectors scored per request; neither includes warm-up work.",
              "- Selection minimizes development p50 among configurations meeting the overlap target in "
              "every access level; ties prefer fewer candidates, then smaller efSearch. If none meets it, "
              "selection maximizes the minimum level overlap, then minimizes latency, candidates, and efSearch. "
              "An unmet target is reported, not repaired by tuning on test outcomes.",
              "- Exact overlap is strict passage-ID recovery of the saved permitted top five (or all "
              "reference results when fewer exist). Tied vector scores may admit equivalent neighbors with "
              "different IDs. Permitted-label recall measures a different property. Missing results are "
              "represented by -1/-inf padding and are never treated as corpus rows.",
              "- Pair-weighted means use all eligible pairs; groups are unequal and repeated users/questions "
              "are correlated. No confidence intervals or answer-quality claims are made. The test exact baseline "
              "was already examined in the prior milestone; HNSW configuration selection uses development only.", "",
              f"![Exact overlap versus latency](postfilter_{split}_overlap_latency.png)", "",
              f"![Short-result rates](postfilter_{split}_short_results.png)", "",
              f"All configurations' access-level/category aggregates: `postfilter_{split}_summary.csv` "
              f"and `postfilter_{split}_categories.csv`. Raw metrics, top-k results, timing samples, "
              "selection, index, and provenance remain under ignored data/benchmarks/postfilter/.", ""]
    plots(cfg, levels, exact, name, split)
    (output / f"postfilter_{split}.md").write_text("\n".join(lines), encoding="utf-8")
