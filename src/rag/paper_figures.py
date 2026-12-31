"""Section 6 figures and pointwise user-cluster intervals."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


def full_interval(h, rng, reps, alpha):
    est = np.zeros(reps)
    for _, g in h.groupby("access_level"):
        u = g.groupby("user_id").full.agg(["sum", "size"]).to_numpy()
        z = u[rng.integers(len(u), size=(len(est), len(u)))].sum(axis=1)
        est += len(g) / len(h) * z[:, 0] / z[:, 1]
    v = h.full.mean()
    l, r = np.quantile(est, [alpha / 2, 1 - alpha / 2])
    return v, l, r


@mpl.rc_context()
def figures(changed, costs, access, out, seed, reps, alpha):
    t = costs.set_index(["source", "access_level"]).p50_ms
    access_rows = {(row["source"], row["group"]): row for row in access.to_dict("records")}
    levels = ["low", "medium", "high"]
    groups = [
        ("Post-filtering", "#257de0", "o", "postfilter_c5_ef32", "postfilter_c500_ef512"),
        ("In-search filtering", "#f47230", "s", "in_search_ef32", "in_search_ef128"),
        ("Per-role indexes", "#00a383", "^", "per_role_ef8", "per_role_ef32"),
    ]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.25), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.997, top=0.90, bottom=0.32, wspace=0.07)
    for ax, l in zip(axes, levels):
        ax.set_xscale("log")
        ax.set_xlim(0.039, 9.5)
        ax.set_xticks([0.0625, 0.25, 1, 4], ["0.06", "0.25", "1", "4"])
        ax.set_ylim(0.795, 1.012)
        ax.set_yticks([0.8, 0.85, 0.9, 0.95, 1])
        ax.grid(color="#e6e6e6", lw=0.45)
        ax.set_title(l.title() + " access")
        ax.set_xlabel("Median latency (ms, log scale)")
        for name, c, m, a, b in groups:
            ax.plot(
                [t[s, l] for s in (a, b)],
                [int(access_rows[s, l]["full"]) / int(access_rows[s, l]["n"]) for s in (a, b)],
                color=c,
                marker=m,
                mec="white",
                mew=0.55,
                ms=5,
                lw=1.3,
                label=name,
            )
        ax.axvline(
            t["reference", l], ls="--", color=".3", lw=1.1, label="Exact search (agreement 1)"
        )
    axes[0].set_ylabel("Full agreement")
    handles, labels = axes[0].get_legend_handles_labels()
    handles = [
        Line2D([], [], marker=m, color=c, linestyle="none", ms=5, mec="white", mew=0.55)
        for _, c, m, _, _ in groups
    ] + [handles[-1]]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.4,
        fontsize=8,
    )
    fig.savefig(out / "answer_latency.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(
        1, 2, figsize=(3.4, 1.65), sharey=True, gridspec_kw={"width_ratios": [5, 3]}
    )
    fig.subplots_adjust(left=0.175, right=0.99, bottom=0.31, top=0.95, wspace=0.12)
    rng = np.random.default_rng(seed)
    points = []
    for ax, key, bins, labs, title in zip(
        axes,
        ["kept", "label"],
        [range(5), ["none", "partial", "all"]],
        [["0", ".2", ".4", ".6", ".8"], ["0", "Some", "1"]],
        ["Exact overlap@5", "Label recall@5"],
    ):
        for i, b in enumerate(bins):
            h = changed[changed[key] == b]
            est = np.zeros(20000)
            for _, g in h.groupby("access_level"):
                u = g.groupby("user_id").full.agg(["sum", "size"]).to_numpy()
                z = u[rng.integers(len(u), size=(len(est), len(u)))].sum(axis=1)
                est += len(g) / len(h) * z[:, 0] / z[:, 1]
            v = h.full.mean()
            l, r = np.quantile(est, [0.025, 0.975])
            points.append([key, b, len(h), h.full.sum(), v, l, r])
            ax.errorbar(
                i,
                v,
                yerr=[[v - l], [r - v]],
                fmt="o",
                ms=4.2,
                capsize=2,
                lw=0.9,
                color=".22",
                mew=0.8,
            )
        ax.set_xlim(-0.5, len(labs) - 0.5)
        ax.set_xticks(range(len(labs)), labs)
        ax.set_ylim(0.28, 0.96)
        ax.set_yticks([0.3, 0.5, 0.7, 0.9])
        ax.grid(axis="y", color="#e6e6e6", lw=0.45)
        ax.set_xlabel(title)
    axes[0].set_ylabel("Full agreement")
    pd.DataFrame(points, columns=["measure", "bin", "n", "full", "rate", "lo", "hi"]).to_csv(
        out / "intervals.csv", index=False
    )
    fig.savefig(out / "answer_recall.pdf")
    plt.close(fig)
