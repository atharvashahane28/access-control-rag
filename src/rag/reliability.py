"""CPU-only development reliability and paired Step 10 diagnostics."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.rag.analysis import REF, digest, interval

SCALE = ["0", "1", "2", "U"]


def kappa(m, weighted=False):
    """Compute Cohen's kappa over one or more square count matrices."""
    n = m.shape[-1]
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    w = distance if weighted else (distance > 0)
    total = m.sum(axis=(-1, -2))
    actual = (m*w).sum(axis=(-1, -2))
    expected = np.einsum("...i,ij,...j->...", m.sum(-1), w, m.sum(-2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(expected > 0, 1 - total*actual/expected, np.nan)


def reliability(frame, selection, settings, seed):
    rng = np.random.default_rng(seed)
    results, matrices = [], []
    users = dict(zip(selection.sample_id.map(lambda i: f"C{i+1:02d}"), selection.user_id))
    parts = frame.decision.str.split("-", expand=True)
    if len(users) != 50 or set(parts[0]) != set(users) or len(frame) != 50:
        raise ValueError("Expected 50 unique development decisions")
    for metric, g in frame.groupby(parts[1]):
        levels = SCALE if metric == "correctness" else SCALE[:3]
        if metric not in ("correctness", "agreement") or len(g) != 25:
            raise ValueError("Expected 25 items per dimension")
        if not g[["Patricio","Atharva","raw"]].isin(levels).all().all():
            raise ValueError("Invalid or failed current rating")
        ids = parts.loc[g.index, 0].map(users)
        codes, unique = pd.factorize(ids)
        size = len(unique)
        weights = rng.multinomial(size, np.ones(size)/size, settings["bootstrap_draws"])
        weights = np.vstack([np.ones(size), weights])[:, codes]
        for a,b in [("Patricio","Atharva"),("Patricio","raw"),("Atharva","raw")]:
            left, right = g[a].to_numpy(), g[b].to_numpy()
            name = "Phi-4" if b == "raw" else b
            idx = np.array([levels.index(x)*len(levels)+levels.index(y) for x,y in zip(left,right)])
            m = (weights @ np.eye(len(levels)**2)[idx]).reshape(-1,len(levels),len(levels))
            for i,x in enumerate(levels):
                for j,y in enumerate(levels):
                    matrices.append(dict(metric=metric, first=a, second=name, row=x, column=y,
                                         count=int(m[0,i,j])))
            row = dict(metric=metric, first=a, second=name, n=len(g), users=size,
                       numeric_n=int(m[0,:3,:3].sum()), matches=int((left==right).sum()))
            rates = dict(exact=(weights @ (left==right))/weights.sum(1),
                         kappa=kappa(m), linear_kappa=kappa(m[:,:3,:3],True))
            if b == "raw" and metric == "correctness":
                previous = g.previous_raw.to_numpy()
                rates["gain"] = rates["exact"] - (weights @ (left==previous))/weights.sum(1)
            for key,v in rates.items():
                good = v[1:][np.isfinite(v[1:])]
                row[key] = v[0]
                row[key+"_valid_draws"] = len(good)
                if len(good):
                    tail = (1-settings["confidence"])/2
                    row[key+"_lo"], row[key+"_hi"] = np.quantile(good,[tail,1-tail])
            results.append(row)
    return pd.DataFrame(results), pd.DataFrame(matrices)


def generation(folder, sample, points):
    meta = json.loads((folder/"meta.json").read_bytes())
    table = folder/"answers.jsonl"
    if digest(table) != meta["answers_sha256"] or meta["split"] != "test":
        raise ValueError("Wrong table or split")
    names = [REF]+[p["name"] for p in points]
    if len(names)!=7 or meta["rows"]!=4200 or len(sample)!=600:
        raise ValueError("Expected six strategies and 600 pairs")
    sample = sample.set_index("sample_id")
    def extract(line):
        r = json.loads(line)
        return dict(sample_id=r["sample_id"], source=r["source"], user_id=r["user_id"],
                    access_level=r["access_level"], question_id=str(r["question_id"]),
                    ids=tuple(r["passage_ids"]), abstained=r["validation"]["abstained"],
                    cap=r["response"]["reached_limit"])
    with table.open("rb") as f:
        rows = pd.DataFrame(extract(l) for l in f)
    if (len(rows)!=4200 or rows.duplicated(["source","sample_id"]).any()
            or set(rows.source)!=set(names) or set(rows.sample_id)!=set(sample.index)):
        raise ValueError("Unexpected source or pair")
    for key in ["user_id","access_level","question_id"]:
        if not rows[key].eq(rows.sample_id.map(sample[key].astype(str))).all():
            raise ValueError("Sample mismatch")
    ref = rows[rows.source==REF].set_index("sample_id")
    x = rows[rows.source!=REF].copy()
    exact = x.sample_id.map(ref.ids)
    x["changed"] = x.ids.ne(exact)
    x["overlap"] = [len(set(a)&set(b))/len(b) for a,b in zip(x.ids,exact)]
    x["either_cap"] = x.cap | x.sample_id.map(ref.cap)
    x["loss"] = x.abstained.astype(int) - x.sample_id.map(ref.abstained).astype(int)
    if x.loc[~x.changed,"loss"].ne(0).any():
        raise ValueError("Unexpected change for an identical context")
    return x


def summaries(x, settings, seed):
    rows = []
    for name, g in x.groupby("source"):
        for tag, subset in [("overall",g), *g.groupby("access_level")]:
            for scope, b in [("all",subset),("changed",subset[subset.changed]),
                             ("changed_uncapped",subset[subset.changed & ~subset.either_cap])]:
                lo, hi = interval(b,settings,seed)
                rows.append(dict(source=name,level=tag,scope=scope,n=len(b),users=b.user_id.nunique(),
                    changed=b.changed.sum(),overlap=b.overlap.mean(),abstentions=b.abstained.sum(),
                    new_abstentions=b.loss.eq(1).sum(),new_answers=b.loss.eq(-1).sum(),
                    delta=b.loss.mean(),lo=lo,hi=hi,capped=b.either_cap.sum()))
    return pd.DataFrame(rows)


def contrasts(x, points, settings, seed):
    """Three exploratory paired differences in abstention, with Bonferroni intervals."""
    names = sorted(p["name"] for p in points if p["kind"] == "lossy")
    if len(names) != 3:
        raise ValueError("Expected three lossy methods")
    adjusted = dict(settings, confidence=1-(1-settings["confidence"])/3,
                    bootstrap_draws=max(10000, settings["bootstrap_draws"]))
    pivot = x.pivot(index=["sample_id","user_id","access_level"], columns="source", values="loss")
    if pivot[names].isna().any().any():
        raise ValueError("Missing matched observation")
    rows = []
    for a,b in combinations(names,2):
        diff = (pivot[a]-pivot[b]).rename("loss").reset_index()
        lo,hi = interval(diff, adjusted, seed)
        rows.append(dict(first=a, second=b, pairs=len(diff), delta=diff.loss.mean(),
                         lo=lo, hi=hi, confidence=adjusted["confidence"], draws=adjusted["bootstrap_draws"]))
    return pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ["decisions","selection","generation","out"]:
        cli.add_argument("--"+field, type=Path, required=True)
    args = cli.parse_args()
    cfg = load_config()
    settings, seed = cfg["answer_analysis"], cfg["seed"]
    root = cfg["paths"]["results_dir"]
    inputs = [args.decisions,args.selection,args.generation/"meta.json",
              root/"answer_sample.csv",root/"operating_points.json"]
    rel, cm = reliability(pd.read_csv(args.decisions,dtype=str,keep_default_na=False),
                          pd.read_csv(args.selection),settings,seed)
    points = json.loads(inputs[4].read_bytes())
    x = generation(args.generation,pd.read_csv(inputs[3]),points)
    summary = summaries(x,settings,seed)
    differences = contrasts(x,points,settings,seed)
    args.out.mkdir(parents=True,exist_ok=False)
    for name, frame in [("dev_reliability",rel),("dev_confusion",cm),("test_generation",summary),
                        ("test_lossy_contrasts",differences)]:
        frame.to_csv(args.out/(name+".csv"),index=False)
    (args.out/"metadata.json").write_text(json.dumps(dict(seed=seed,settings=settings,
        inputs={p.name:digest(p) for p in inputs},files={p.name:digest(p) for p in args.out.glob("*.csv")}),
        indent=2),encoding="utf8")
    print(rel.round(3).to_string(index=False))
    print(summary[(summary.level=="overall") & (summary.scope=="all")].round(4).to_string(index=False))


if __name__=="__main__":
    main()
