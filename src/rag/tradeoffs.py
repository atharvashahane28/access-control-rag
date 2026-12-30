"""Held-out Step 12 comparisons using pooled retrieval timing measurements."""
from itertools import combinations

import numpy as np
import pandas as pd


def contrasts(frame, seed):
    p = frame.pivot(index=["access_level", "user_id", "sample_id"],
                    columns="source", values="adjusted_agreement")
    if p.shape != (600, 6) or not p.isin(["0", "1", "2"]).all().all():
        raise ValueError("Expected six complete matched agreement scores per pair")
    full = p.eq("2").astype(int)
    rng = np.random.default_rng(seed)
    boot = np.zeros((20000, 6))
    for _, group in full.groupby(level=0):
        users = group.groupby(level=1)
        totals, counts = users.sum(), users.size()
        if len(totals) < 2:
            raise ValueError("Insufficient user clusters")
        w = rng.multinomial(len(totals), np.ones(len(totals))/len(totals), len(boot))
        boot += (w @ totals.to_numpy()) / (w @ counts.to_numpy())[:, None] * (len(group)/len(p))
    rows = []
    for i, j in combinations(range(6), 2):
        a, b = full.columns[i], full.columns[j]
        lo, hi = np.quantile(boot[:, i]-boot[:, j], [.025/15, 1-.025/15])
        rows.append(dict(first=a, second=b, full_rate_diff=full[a].mean()-full[b].mean(),
                         lo=lo, hi=hi, provenance="TEST"))
    return pd.DataFrame(rows)


def publish(df, costs, timings, out, seed):
    if not costs.provenance.eq("TEST").all():
        raise ValueError("Only use shared test timings with verified results")
    timing = timings.copy()
    timing.index = (timing.strategy+"_"+timing.name).mask(timing.strategy.eq("exact"), "reference")
    if not timing.index.is_unique:
        raise ValueError("Duplicate pooled timings")
    rows = []
    for source, group in df.groupby("source"):
        t = timing.loc[source]
        c = costs[costs.source.eq(source)]
        if c.memory_mib.nunique() != 1 or set(c.access_level) != {"low","medium","high"}:
            raise ValueError("Inconsistent serving cost")
        for r in c.itertuples():
            if not np.isclose(t["p50_ms_"+r.access_level], r.p50_ms, rtol=0, atol=.000051):
                raise ValueError("Pooled timing session differs from access-level costs")
        row = dict(source=source, p50_ms=t.p50_ms, p95_ms=t.p95_ms,
                   memory_mib=c.memory_mib.iloc[0], speedup=timing.loc["reference","p50_ms"]/t.p50_ms)
        if source != "reference":
            for key in ("adjusted_agreement","adjusted_reverse","raw_agreement","raw_reverse"):
                row[key] = group[key].eq("2").sum()
            row["changed"] = group.ordered_change.sum()
            row["changed_full"] = (group.adjusted_agreement.eq("2") & group.ordered_change).sum()
        rows.append(row)
    report = pd.DataFrame(rows).assign(provenance="TEST")
    paired = contrasts(df[df.source.ne("reference")], seed)
    report.to_csv(out/"tradeoffs.csv", index=False)
    paired.to_csv(out/"paired_full_rate_differences.csv", index=False)
    figure(report, out)


def figure(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = report.dropna().sort_values("adjusted_agreement")
    labels={'in_search_ef128':'In-search   ef128','in_search_ef32':'In-search   ef32','postfilter_c5_ef32':'Post-filter   c5 / ef32','postfilter_c500_ef512':'Post-filter   c500 / ef512','per_role_ef32':'Per-role   ef32','per_role_ef8':'Per-role   ef8'}
    fig,ax=plt.subplots(1,3,figsize=(13,5.6),gridspec_kw={'width_ratios':[1.35,1.15,1]})
    fig.subplots_adjust(left=.20,right=.98,bottom=.23,top=.72,wspace=.16)
    fig.text(.035,.92,'STEP 12    /    PERMISSION-AWARE RAG     +     TEST RESULTS',fontsize=10,color='#08776b',weight='bold')
    fig.text(.035,.814,'Answer preservation and the cost of retrieval',fontsize=23,weight='bold',color='#163549')
    for k,(col,scale,title) in enumerate([('adjusted_agreement',20,'Answers below full agreement'),('p50_ms',2.3,'Median search time (ms)'),('memory_mib',5200,'Serving memory (MiB)')]):
        a=ax[k];a.set_xlim(0,scale if k else 107);a.set_ylim(-.52,5.52);a.set_xticks([]);a.set_yticks([]);a.spines[:].set_visible(False)
        a.set_title(title,loc='left',fontsize=11,pad=12,weight='bold',color='#163549')
        for i,(name,row) in enumerate(d.set_index('source').iterrows()):
            c='#05776a' if name.startswith('in_') else ('#b8582c' if name.startswith('post') else '#566aa0')
            v=600-row[col] if not k else row[col]
            if name=='in_search_ef128': a.axhspan(i-.46,i+.46,color='#e6f6f1')
            if not k:a.text(-4,i,labels[name],ha='right',va='center',weight='bold' if name=='in_search_ef128' else 'normal',color=c,fontsize=11)
            a.barh(i,v,height=.31,color=c)
            a.text(v+a.get_xlim()[1]*.025,i,[f'{v:.0f}',f'{v:.3f}',f'{v:,.0f}'][k],va='center',color='#163549',weight='bold')
    fig.text(.035,.118,'Lower is better in each column. Out of 600 pairs per setting, a score below 2 means partial agreement or disagreement with the exact answer.',fontsize=10,color='#163549')
    fig.text(.035,.06,'Adjusted Phi-4 scores, primary order. Shared CPU benchmark excludes embedding and generation. Exact search used 2.281 ms and 7,225 MiB.',fontsize=9,color='#516673')
    fig.savefig(out/'tradeoffs.png',dpi=155)
