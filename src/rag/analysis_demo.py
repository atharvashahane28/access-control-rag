"""Deterministic stress fixture for the Step 11 CSV contract. No inference."""
import numpy as np
import pandas as pd

LEVELS = ("low", "medium", "high")


def simulate(sample, cfg):
    rng = np.random.default_rng(cfg["seed"])
    demo = cfg["answer_analysis"]["demo"]
    k = cfg["retrieval"]["k"]
    scores, costs = [], []
    for name, (_, times, memory) in demo.items():
        for level, t in zip(LEVELS, times, strict=True):
            costs.append(dict(session="SIMULATED", source=name, access_level=level,
                              p50_ms=t, p95_ms=t*1.8, memory_mib=memory))
    for pair in sample.to_dict("records"):
        level = LEVELS.index(pair["access_level"])
        sufficient = int(rng.random() > .14)
        ref = int(rng.choice([0, 1, 2], p=[.13, .27, .60]))
        ref_abstain = ref == 0 and rng.random() < .6
        ref_recall = float(rng.choice([0, .5, 1]))
        ref_ground = int(rng.choice([1, 2], p=[.12, .88]))
        for name, (rates, _, _) in demo.items():
            baseline = name == "reference"
            change = rng.random() < rates[level]
            count, overlap, recall = k, 1., ref_recall
            score, ground, abstain = ref, ref_ground, ref_abstain
            agreement = "NA" if baseline else 2
            if change:
                if name == "postfilter_c5_ef32":
                    count = int(rng.integers(0, k+1))
                overlap = min(count, k-int(rng.choice([0, 1, 2], p=[.1, .65, .25])))/k
                recall = float(rng.choice([0, .5, 1])) if overlap < 1 else ref_recall
                abstain = count == 0 or rng.random() < .20*(1-overlap)
                delta = -1 if rng.random() < .75*(1-overlap) else int(rng.random() < .07)
                score = 0 if abstain else max(0, min(2, ref+delta))
                ground = 2 if count == 0 else int(rng.choice([0, 1, 2], p=[.08, .18, .74]))
                agreement = 0 if abstain != ref_abstain else 2-abs(score-ref)
            raw = dict(sufficiency=sufficient, correctness=score if sufficient else "U",
                       grounding=ground, agreement=agreement, reverse=agreement)
            if change and rng.random() < .10:
                raw["reverse"] = (agreement+1) % 3
            if change and rng.random() < .025:
                raw["correctness"] = "ERROR"
            adjusted = raw.copy()
            if change and abstain and sufficient and rng.random() < .25:
                raw["correctness"] = 1
                adjusted["correctness"] = 0
            scores.append(dict(pair, provenance="SIMULATED", source=name,
                               reused_from="" if baseline or change else "reference",
                               passage_count=count, ordered_change=change, exact_overlap=overlap,
                               relevance_recall=recall, abstained=abstain, generation_flags="",
                               distinct_orders=change, notes="check order" if raw["reverse"] != agreement else "",
                               changed="correctness" if raw != adjusted else "",
                               **{mode+"_"+m: v for mode, d in [("raw", raw), ("adjusted", adjusted)]
                                  for m, v in d.items()}))
    return pd.DataFrame(scores), pd.DataFrame(costs)
