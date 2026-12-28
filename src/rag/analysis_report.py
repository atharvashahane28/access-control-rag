"""Offline dashboard and a static figure for paired comparisons."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.rag.analysis_demo import LEVELS


def render(out, table, costs, label, settings, sample):
    data = table[table["mode"].eq("adjusted")]
    overall = data[data.dimension.eq("overall") & data.source.ne("reference")].set_index("source")
    names = list(overall.index)
    colors = ["#08786c" if "in_search" in n else "#4563a4" if "per_role" in n else "#be542d"
              for n in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.215, right=.965, top=.76, bottom=.19, wspace=.26)
    fig.text(.025,.926,label+"    /    STEP 12     •     PAIRED COMPARISONS",weight="bold",color="#a4401b")
    fig.text(.025,.84,"Correctness loss relative to exact search",size=22,weight="bold",color="#152d41")
    left.axvline(0, color="#73869a", lw=1, ls="--")
    for i, (_, r) in enumerate(overall.iterrows()):
        left.plot([r.lo,r.hi],[i,i],color=colors[i],lw=3)
        left.scatter(r.loss,i,color=colors[i],s=85,zorder=3,edgecolor="white")
    left.set_yticks(range(len(names)), [n.replace("_"," ") for n in names])
    left.set_ylim(len(names)-.5,-.5)
    left.set_title("All matched pairs", loc="left",weight="bold",pad=12)
    left.set_xlabel("Mean loss in score points    →    worse",labelpad=10)
    left.grid(axis="x",alpha=.18)
    left.spines[:].set_visible(False)
    groups = data[data.dimension.eq("access_level")].pivot(index="source", columns="group", values="loss")
    mat = groups.reindex(index=names,columns=LEVELS).to_numpy(float)
    lim = max(.01, np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else .01)
    right.imshow(mat, cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto")
    for (i,j), val in np.ndenumerate(mat):
        right.text(j,i,f"{val:+.3f}" if np.isfinite(val) else "—",ha="center",va="center",
                   color="white" if abs(val)>.62*lim else "#142538",weight="bold")
    right.set_xticks(range(len(LEVELS)), [x.title() for x in LEVELS])
    right.set_yticks([])
    right.spines[:].set_visible(False)
    right.set_title("By access level",loc="left",weight="bold",pad=12)
    fig.text(.025,.073,f"Adjusted scores  •  {settings['confidence']:.0%} user-cluster bootstrap intervals  •  Positive values indicate lower correctness. Missing scores are excluded pairwise.",size=10)
    fig.text(.025,.031,"Synthetic outcomes for pipeline testing only. No model was run." if label=="SIMULATED" else "Descriptive sample estimates. Access groups contain different questions.",color="#a4401b",size=10)
    fig.savefig(out / (label+"_loss.png"),dpi=160)
    plt.close(fig)
    # Show loss conditional on overlap without pooling unrelated settings.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.19, hspace=.52, wspace=.17)
    fig.text(.03,.935,label+"    /    STEP 12     •     RETRIEVAL AND ANSWERS",weight="bold",color="#a4401b")
    fig.text(.03,.86,"How does loss vary with exact overlap?",size=22,weight="bold",color="#152d41")
    for ax, source, color in zip(axes.flat, names, colors, strict=True):
        obs = data[(data.source == source) & (data.dimension == "exact_overlap") & (data.scored > 0)]
        ax.axhline(0, color="#8899a6", ls="--", lw=1)
        ax.vlines(obs.overlap, obs.lo, obs.hi, color=color, linewidth=1.6)
        ax.scatter(obs.overlap, obs.loss, s=26+obs.scored*.42, color=color, edgecolors="white", zorder=3)
        ax.set_title(source.replace("_", " "),loc="left",size=11,weight="bold")
        ax.set_xlim(-.09,1.09)
        ax.set_xticks(np.linspace(0,1,6))
        ax.spines[:].set_visible(False)
        ax.grid(alpha=.15)
    fig.supylabel("Mean correctness loss",x=.018,size=11)
    fig.supxlabel("Share of the exact top five retrieved",y=.104,size=11)
    fig.text(.03,.045,"Larger dots indicate more scorable pairs. Lines show user bootstrap intervals when available. Sparse cells are descriptive.",size=10)
    fig.savefig(out / (label+"_overlap.png"),dpi=160)
    plt.close(fig)
    payload = dict(rows=json.loads(table.to_json(orient="records")),
                   costs=[] if costs is None else json.loads(costs.to_json(orient="records")),
                   label=label, n=len(sample), users=sample.user_id.nunique(),
                   confidence=f"{settings['confidence']:.0%}", draws=settings["bootstrap_draws"])
    template = Path(__file__).with_name("analysis_report.html").read_text(encoding="utf8")
    (out / "index.html").write_text(template.replace("__DATA__",json.dumps(payload,allow_nan=False).replace("<","\\u003c")),encoding="utf8")
