"""Step 12. Paired answer outcomes with access-stratified user bootstrap."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.rag.analysis_demo import LEVELS, simulate

KEY = "sample_id"
REF = "reference"
MODES = ("adjusted", "raw")
METRICS = ("correctness", "agreement", "reverse", "grounding", "sufficiency")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(frame, sample, sources, k):
    df = frame.copy()
    if (len(df) != len(sample)*len(sources) or set(df.source) != set(sources)
            or df.duplicated([KEY, "source"]).any() or not sample.question_id.is_unique
            or not sample.sample_id.is_unique or not sample.workload_id.is_unique):
        raise ValueError("Expected one row per frozen pair and source")
    merged = df.merge(sample, on=list(sample), how="inner", validate="many_to_one")
    if len(merged) != len(df):
        raise ValueError("Mismatched sample metadata")
    for col in ["ordered_change", "abstained", "distinct_orders"]:
        if not df[col].astype(str).isin(["True", "False"]).all():
            raise ValueError("Invalid boolean " + col)
        df[col] = df[col].astype(str).eq("True")
    for col in ["exact_overlap", "relevance_recall", "passage_count"]:
        df[col] = pd.to_numeric(df[col])
        if not df[col].between(0, k if col == "passage_count" else 1).all():
            raise ValueError("Invalid " + col)
    ref = df.source.eq(REF)
    if ((df.passage_count % 1 != 0).any() or (df.exact_overlap*k > df.passage_count+1e-9).any()
            or (df.loc[~df.ordered_change, "exact_overlap"] != 1).any()
            or df.loc[ref, "ordered_change"].any()):
        raise ValueError("Invalid context alignment")
    for mode in MODES:
        for metric in METRICS:
            col = mode + "_" + metric
            values = df[col].astype(str)
            allowed = {"0", "1", "ERROR"}
            if metric != "sufficiency":
                allowed.add("2")
            if metric == "correctness":
                allowed.add("U")
            valid = values.isin(allowed)
            if metric in ("agreement", "reverse"):
                valid = (ref & values.eq("NA")) | (~ref & valid)
            if not valid.all():
                raise ValueError("Invalid score " + col)
    stable = df.loc[~df.ordered_change]
    for metric in ("raw_correctness", "adjusted_correctness", "abstained", "relevance_recall"):
        if stable.groupby(KEY)[metric].nunique().gt(1).any():
            raise ValueError("Inconsistent unchanged context")
    return df.sort_values([KEY, "source"]).reset_index(drop=True)


def interval(g, settings, seed):
    # Cluster by user, resample independently inside levels and retain their sample mix.
    observed = g.dropna(subset=["loss"])
    reps = settings["bootstrap_draws"]
    rng = np.random.default_rng(seed)
    estimates = np.zeros(reps)
    if observed.empty:
        return np.nan, np.nan
    for _, level in observed.groupby("access_level"):
        totals = level.groupby("user_id").loss.agg(["sum", "size"]).to_numpy()
        if len(totals) < 2:
            return np.nan, np.nan
        draws = rng.integers(len(totals), size=(reps, len(totals)))
        sums = totals[draws].sum(axis=1)
        estimates += (len(level)/len(observed)) * sums[:, 0]/sums[:, 1]
    tail = (1-settings["confidence"])/2
    return tuple(np.quantile(estimates, [tail, 1-tail]))


def paired(df, mode, k):
    x = df.copy()
    for metric in METRICS:
        col = x[mode+"_"+metric]
        x[metric] = pd.to_numeric(col, errors="coerce").astype(float)
    x["error"] = x[[mode+"_"+m for m in METRICS]].eq("ERROR").any(axis=1)
    x["unscorable"] = x[mode+"_correctness"].eq("U")
    x["override"] = x.changed.fillna("").ne("")
    x["retrieval"] = np.select([x.passage_count.eq(0), x.passage_count.lt(k)],
                                ["empty", "short"], default="full")
    x["context"] = x.ordered_change.map({True: "changed", False: "unchanged"})
    ref = x[x.source.eq(REF)].set_index(KEY)
    capped = x.generation_flags.fillna("").str.split("|", regex=False).map(
        lambda flags: "possible_truncation" in flags)
    x["either_capped"] = capped | x.sample_id.map(
        capped[x.source.eq(REF)].set_axis(ref.index))
    for m in ["correctness", "grounding", "abstained"]:
        x["ref_"+m] = x.sample_id.map(ref[m])
    x["loss"] = x.ref_correctness - x.correctness
    x["ground_loss"] = x.ref_grounding - x.grounding
    x["abstention_delta"] = x.abstained.astype(float)-x.ref_abstained.astype(float)
    x["complete"] = x.correctness.notna().groupby(x.sample_id).transform("all")
    return x


def describe(g, settings, seed):
    valid = g[g.loss.notna()]
    low, high = interval(g, settings, seed)
    orders = g[g.distinct_orders & g.agreement.notna() & g.reverse.notna()]
    agree_lo, agree_hi = interval(g.assign(loss=g.agreement), settings, seed)
    abstain_lo, abstain_hi = interval(g.assign(loss=g.abstention_delta), settings, seed)
    observed = g.agreement.dropna()
    return dict(full=int(observed.eq(2).sum()), partial=int(observed.eq(1).sum()),
                disagree=int(observed.eq(0).sum()), n=len(g), users=g.user_id.nunique(), scored=len(valid),
                scored_users=valid.user_id.nunique(), loss=valid.loss.mean(), lo=low, hi=high,
                reference=valid.ref_correctness.mean(), quality=valid.correctness.mean(),
                worse=valid.loss.gt(0).mean(), better=valid.loss.lt(0).mean(),
                overlap=g.exact_overlap.mean(), recall=g.relevance_recall.mean(),
                changed_count=int(g.ordered_change.sum()), abstention=g.abstained.mean(),
                abstention_delta=g.abstention_delta.mean(), grounding=g.grounding.mean(),
                grounding_loss=g.ground_loss.mean(), grounding_n=g.ground_loss.count(),
                agreement=g.agreement.mean(), agreement_n=g.agreement.count(),
                agreement_lo=agree_lo, agreement_hi=agree_hi,
                abstention_delta_lo=abstain_lo, abstention_delta_hi=abstain_hi,
                new_abstentions=g.abstention_delta.eq(1).sum(),
                new_answers=g.abstention_delta.eq(-1).sum(), capped_pairs=g.either_capped.sum(),
                insufficient=g.unscorable.sum(), error_rows=g.error.sum(), overrides=g.override.sum(),
                valid_orders=len(orders), flips=orders.agreement.ne(orders.reverse).sum())


def summarize(x, cfg):
    out = []
    for source, group in x.groupby("source"):
        def add(dim, label, frame):
            out.append(dict(source=source, dimension=dim, group=label,
                            **describe(frame, cfg["answer_analysis"], cfg["seed"])))
        add("overall", "all", group)
        if source != REF:
            add("sensitivity", "changed_uncapped", group[group.ordered_change & ~group.either_capped])
        for dim in ["access_level", "question_type", "retrieval", "context", "exact_overlap"]:
            for label, frame in group.groupby(dim):
                add(dim, str(label), frame)
        for dims in [["access_level", "question_type"], ["access_level", "context"],
                     ["access_level", "retrieval"]]:
            for labels, frame in group.groupby(dims):
                add("+".join(dims), "/".join(labels), frame)
    return pd.DataFrame(out)


def cost_table(x, costs, margin, simulated):
    keys = ["source", "access_level"]
    expected = set(zip(x.source, x.access_level))
    if (set(zip(costs.source, costs.access_level)) != expected or costs.duplicated(keys).any()
            or costs.session.nunique() != 1 or costs.session.isna().any()
            or costs.session.astype(str).str.strip().eq("").any()
            or costs.session.eq("SIMULATED").any() != simulated):
        raise ValueError("Expected complete, comparable timings from one session")
    values = costs[["p50_ms", "p95_ms", "memory_mib"]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any() or (values[:, 0] > values[:, 1]).any():
        raise ValueError("Invalid costs")
    shared = x[x.complete].groupby(keys).agg(common_n=("loss", "size"),
                                             common_loss=("loss", "mean")).reset_index()
    result = costs.merge(shared, how="left", on=keys, validate="one_to_one")
    result["margin"] = margin
    result["within_margin"] = (result.common_loss.le(margin) & result.common_n.gt(0)
                               if margin is not None else None)
    return result


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--simulate", action="store_true")
    choice.add_argument("--run", type=Path, help="Verified Step 11.4 run directory")
    parser.add_argument("--costs", type=Path)
    parser.add_argument("--timings", type=Path, help="Shared pooled test timing summary")
    parser.add_argument("--margin", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.timings and (args.simulate or not args.costs):
        parser.error("--timings requires verified scores and --costs")
    results = cfg["paths"]["results_dir"]
    path = results / "answer_sample.csv"
    sample = pd.read_csv(path, keep_default_na=False)
    inputs = {"sample": digest(path)}
    settings = cfg["answer_analysis"]
    costs = None
    if args.simulate:
        if args.costs or args.margin is not None:
            parser.error("Simulation uses only demo costs and margin")
        frame, costs = simulate(sample, cfg)
        sources = list(settings["demo"])
        margin = settings["demo_margin"]
        label = "SIMULATED"
    else:
        meta = json.loads((args.run / "scores_meta.json").read_bytes())
        scores = args.run / "scores.csv"
        if digest(scores) != meta["files"]["scores.csv"]:
            raise ValueError("Score checksum mismatch")
        frame = pd.read_csv(scores, keep_default_na=False)
        points = results / "operating_points.json"
        from src.rag.generation import check_points
        operating = json.loads(points.read_bytes())
        check_points(operating, cfg["generation"])
        sources = [REF] + [p["name"] for p in operating]
        if ("provenance" in frame or meta["rows"] != len(frame)
                or meta["by_source"] != frame.source.value_counts().to_dict()):
            raise ValueError("Invalid Step 11.4 manifest or synthetic scores")
        inputs.update(scores=digest(scores), operating_points=digest(points),
                      manifest=digest(args.run / "scores_meta.json"))
        label = "TEST"
        settings = {k: settings[k] for k in ("bootstrap_draws", "confidence")}
        if args.costs:
            margin = args.margin
            if margin is not None and not 0 <= margin <= 2:
                parser.error("Optional pre-agreed margin must be in [0,2]")
            costs = pd.read_csv(args.costs)
            inputs["costs"] = digest(args.costs)
    k = cfg["retrieval"]["k"]
    df = validate(frame, sample, sources, k)
    tables, cost = [], None
    for mode in MODES:
        x = paired(df, mode, k)
        tables.append(summarize(x, cfg).assign(mode=mode, provenance=label))
        if mode == "adjusted" and costs is not None:
            cost = cost_table(x, costs, margin, args.simulate).assign(provenance=label)
    summary = pd.concat(tables, ignore_index=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.simulate:
        df.to_csv(out / "SIMULATED_scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    if cost is not None:
        cost.to_csv(out / "costs.csv", index=False)
    if args.timings:
        from src.rag.tradeoffs import publish
        publish(df, cost, pd.read_csv(args.timings), out, cfg["seed"])
        inputs["timings"] = digest(args.timings)
        settings.update(contrast_draws=20000, contrast_family_alpha=0.05)
    from src.rag.analysis_report import render
    render(out, summary, cost, label, settings, sample)
    code = {n: digest(Path(__file__).with_name(n)) for n in
            ["analysis.py", "analysis_demo.py", "analysis_report.py", "analysis_report.html"]}
    if args.timings:
        code["tradeoffs.py"] = digest(Path(__file__).with_name("tradeoffs.py"))
    metadata = dict(provenance=label, seed=cfg["seed"], settings=settings, inputs=inputs,
                    code=code, margin=margin if cost is not None else None,
                    rows=len(df), files={p.name: digest(p) for p in out.iterdir()})
    (out / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(label, len(df), "rows", out.resolve())


if __name__ == "__main__":
    main()
