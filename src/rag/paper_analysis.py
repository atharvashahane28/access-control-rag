"""Exploratory supplement. Run from repo root with python -m src.rag.paper_analysis."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.config import load_config, set_seed
from src.rag.analysis import digest, paired
from src.rag.paper_figures import figures, full_interval
from src.rag.retest import bare_overcredit

ROOT = Path("data/rag")
OUT = ROOT / "TEST/section6"


def load(k, meta, out):
    path = ROOT / "verified_judge/scores.csv"
    if meta["provenance"] != "TEST" or digest(path) != meta["inputs"]["scores"]:
        raise ValueError("Expected verified TEST scores")
    for filename in ("costs.csv", "summary.csv"):
        if digest(ROOT / "TEST/publish" / filename) != meta["files"][filename]:
            raise ValueError("Changed input: " + filename)
    (answers,) = ROOT.glob("step10_audit/generation/runs/*/answers.jsonl")
    a = pd.read_json(answers, lines=True)
    keys = [
        "sample_id",
        "source",
        "question_id",
        "workload_id",
        "user_id",
        "access_level",
        "question_type",
    ]
    scores = pd.read_csv(path, keep_default_na=False, dtype={"adjusted_correctness": str})
    d = scores.merge(a[keys + ["passage_ids", "response", "validation"]], on=keys, validate="1:1")
    if (
        not d[keys].equals(scores[keys])
        or len(d) != meta["rows"]
        or len(a) != len(d)
        or not d.abstained.eq(d.validation.map(lambda v: v["abstained"])).all()
    ):
        raise ValueError("Generation and score rows do not match")
    d["answer"] = d.response.map(lambda r: r["answer"].strip())
    mask = pd.Series([bare_overcredit(t, v) for t, v in zip(d.answer, d.adjusted_correctness)])
    d.loc[mask, "adjusted_correctness"] = "0"
    d.loc[mask, "changed"] = d.loc[mask, "changed"].map(
        lambda tags: "|".join(dict.fromkeys([*filter(None, tags.split("|")), "correctness"]))
    )

    d = paired(d, "adjusted", k)
    ref = d[d.source == "reference"].set_index("sample_id")
    x = d[d.source != "reference"].copy()
    x["other"] = x.sample_id.map(ref.answer)
    if x.agreement.isna().any() or x.other.isna().any():
        raise ValueError("Missing paired agreement")
    changed = x[x.ordered_change]
    one = changed[changed.abstained.ne(changed.ref_abstained)]
    full = x.agreement.eq(2)
    strict = full & x.abstained.eq(x.ref_abstained)
    x.assign(full=full, strict=strict).groupby("source").agg(
        comparisons=("full", "size"), full=("full", "sum"), strict_full=("strict", "sum")
    ).to_csv(out / "strict.csv")
    matches = one[one.agreement.eq(2)]
    empty = changed[changed.passage_count.eq(0) & changed.agreement.eq(2)]
    audit = {
        "bare_positive_distinct": int(d.loc[mask, "sample_id"].nunique()),
        "bare_positive_rows": int(mask.sum()),
        "one_sided": len(one),
        "full_one_sided": len(matches),
        "distinct_full_one_sided": len(matches.drop_duplicates(["sample_id", "answer", "other"])),
        "strict_full": int(changed.agreement.eq(2).sum()) - len(matches),
        "changed": len(changed),
        "empty_full_both_flags": int((empty.abstained & empty.ref_abstained).sum()),
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    ids = x.sample_id.map(ref.passage_ids)
    x["kept"] = [len(set(i) & set(j)) for i, j in zip(ids, x.passage_ids)]
    x["first_missing"] = [i[0] not in j for i, j in zip(ids, x.passage_ids)]
    if not (
        np.allclose(x.kept / k, x.exact_overlap)
        and x.passage_ids.map(len).eq(x.passage_count).all()
        and all((i != j) == c for i, j, c in zip(ids, x.passage_ids, x.ordered_change))
    ):
        raise ValueError("Retrieved passages disagree with saved scores")
    corrected = scores.copy()
    corrected["adjusted_correctness"] = d.adjusted_correctness
    corrected["changed"] = d.changed
    corrected.to_csv(out / "scores_corrected.csv", index=False)
    d.assign(corrected=mask).groupby("source").agg(
        corrections=("corrected", "sum"),
        scorable=("correctness", "count"),
        adjusted_mean=("correctness", "mean"),
    ).to_csv(out / "correctness.csv", float_format="%.6f")
    x["full"] = x.agreement.eq(2)
    x["new_refusal"] = x.abstained & ~x.ref_abstained
    x["resumed"] = ~x.abstained & x.ref_abstained
    x["label"] = np.where(
        x.relevance_recall == 0, "none", np.where(x.relevance_recall == 1, "all", "partial")
    )
    x["label_delta"] = np.sign(x.relevance_recall - x.sample_id.map(ref.relevance_recall))
    x["miss"] = 1 - x.full.astype(float)
    return x


def table(x, keys, name, folder):
    g = x.groupby(keys)
    out = g.agg(
        n=("full", "size"),
        users=("user_id", "nunique"),
        full=("full", "sum"),
        rate=("full", "mean"),
        agreement=("agreement", "mean"),
        abstain=("abstained", "sum"),
        ref_abstain=("ref_abstained", "sum"),
        new=("new_refusal", "sum"),
        resumed=("resumed", "sum"),
        first_missing=("first_missing", "mean"),
        overlap=("exact_overlap", "mean"),
        recall=("relevance_recall", "mean"),
    )
    out.to_csv(folder / (name + ".csv"), float_format="%.6f")
    return out


def contrasts(x, scope, seed, reps, alpha):
    # Resample entire users together across policies. Preserve access mix within each cell.
    rng = np.random.default_rng(seed)
    draws = {}
    for level, g in x.groupby("access_level"):
        users = sorted(g.user_id.unique())
        draws[level] = (users, rng.multinomial(len(users), np.ones(len(users)) / len(users), reps))

    def mean(g, col):
        estimate = np.zeros(reps)
        for level, h in g.groupby("access_level"):
            users, w = draws[level]
            sums = h.groupby("user_id")[col].agg(["sum", "size"]).reindex(users, fill_value=0)
            num, den = (w @ sums.to_numpy(dtype=float)).T
            estimate += (
                len(h) / len(g) * np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
            )
        return np.r_[g[col].mean(), estimate]

    def report(name, v):
        valid = v[1:][np.isfinite(v[1:])]
        tail = alpha / 2
        family = 3 * x.source.nunique()
        limits = np.quantile(valid, [tail, 1 - tail])
        simultaneous = (
            np.quantile(valid, [tail / family, 1 - tail / family])
            if scope.startswith("all")
            else [np.nan, np.nan]
        )
        return [scope, name, v[0], *limits, *simultaneous, len(valid)]

    rows = []
    if scope.startswith("changed"):
        rows.append(
            report(
                "miss when recall drops minus stable",
                mean(x[x.label_delta < 0], "miss") - mean(x[x.label_delta == 0], "miss"),
            )
        )
    if scope.startswith("all"):
        for source, g in x.groupby("source"):
            h = g[g.question_type == "in_department"]
            rows.append(
                report(
                    source + " high - low in department full",
                    mean(h[h.access_level == "high"], "full")
                    - mean(h[h.access_level == "low"], "full"),
                )
            )
            h = g[g.access_level != "low"]
            for t in ["cross_department", "mixed"]:
                diff = (
                    sum(
                        mean(f[f.question_type == t], "full")
                        - mean(f[f.question_type == "in_department"], "full")
                        for _, f in h.groupby("access_level")
                    )
                    / 2
                )
                rows.append(report(source + " " + t + " - in department full", diff))
    return rows


def main():
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    publish = ROOT / "TEST/publish"
    meta = json.loads((publish / "meta.json").read_text())
    if meta["seed"] != seed:
        raise ValueError("Unexpected test seed")
    reps = meta["settings"]["contrast_draws"]
    alpha = meta["settings"]["contrast_family_alpha"]
    k = cfg["retrieval"]["k"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="Fresh private output directory under data/rag"
    )
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(ROOT.resolve()):
        raise ValueError("Keep row-level results under data/rag")
    out.mkdir(parents=True)
    x = load(k, meta, out)
    print((out / "audit.json").read_text())
    changed = x[x.ordered_change].copy()
    table(changed, ["retrieval"], "changed_length", out)
    table(changed, ["label_delta"], "recall_change", out)
    table(changed, ["source", "kept"], "rank", out)
    summary = pd.read_csv(publish / "summary.csv")
    access = summary[
        (summary["mode"] == "adjusted")
        & (summary.source != "reference")
        & (summary.dimension == "access_level")
    ].copy()
    rng = np.random.default_rng(seed)
    cells = []
    for (source, level), h in x.groupby(["source", "access_level"]):
        row = access[(access.source == source) & (access.group == level)]
        if row.full.item() != h.full.sum() or row.n.item() != len(h):
            raise ValueError("TEST summary disagrees with paired scores")
        cells.append(
            [
                source,
                level,
                len(h),
                h.user_id.nunique(),
                h.full.sum(),
                *full_interval(h, rng, reps, alpha),
                row.agreement.item(),
                row.agreement_lo.item(),
                row.agreement_hi.item(),
            ]
        )
    columns = [
        "source",
        "access_level",
        "n",
        "users",
        "full",
        "rate",
        "lo",
        "hi",
        "mean_score",
        "mean_lo",
        "mean_hi",
    ]
    pd.DataFrame(cells, columns=columns).to_csv(
        out / "access.csv", index=False, float_format="%.6f"
    )
    rows = []
    for scope, frame in [
        ("all", x),
        ("changed", changed),
        ("changed_uncapped", changed[~changed.either_capped]),
        ("all_reverse", x.assign(full=x.reverse.eq(2))),
    ]:
        rows.extend(contrasts(frame, scope, seed, reps, alpha))
    columns = ["scope", "contrast", "estimate", "lo", "hi", "lo_bonf18", "hi_bonf18", "valid_draws"]
    pd.DataFrame(rows, columns=columns).to_csv(
        out / "contrasts.csv", index=False, float_format="%.6f"
    )
    figures(changed, pd.read_csv(publish / "costs.csv"), access, out, seed, reps, alpha)
    files = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    (out / "meta.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "settings": meta["settings"],
                "manifest": digest(publish / "meta.json"),
                "answers": digest(next(ROOT.glob("step10_audit/generation/runs/*/answers.jsonl"))),
                "files": files,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
