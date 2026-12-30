"""Select unused development questions without inspecting generated answers."""
import json
from pathlib import Path

import numpy as np

from src.config import load_config, set_seed, REPO_ROOT
from src.data import load_corpus
from src.postfilter import benchmark_dir, checked_manifest, load_context, input_signature, dev_inputs
from src.rag.export_full import saved_rows
from src.rag.generation import save_once
from src.rag.judge_v2 import pack, sha
from src.rag.preview import permitted_ids, render
from src.rag.sample import draw


def export(cfg):
    setting = cfg["calibration"]["dev_setting"]
    context = load_context(cfg, "dev", input_signature(cfg))
    org, emb = context["org"], context["emb"]
    ids = emb["passage_ids"]
    if ids != org["departments"].passage_id.tolist():
        raise ValueError("Department mapping changed")
    folder = benchmark_dir(cfg) / "dev" / setting
    manifest = checked_manifest(folder)
    work = context["workload"]
    candidate = saved_rows(folder / "topk.npz", work.workload_id.to_numpy(), cfg["retrieval"]["k"])
    reference = context["reference_rows"]
    past = json.loads((REPO_ROOT / "data/rag/pilot/pilot.json").read_bytes())
    excluded = {c["question_id"] for c in past["cases"]}
    choices = work.loc[~work.question_id.isin(excluded) & np.any(candidate != reference, axis=1)]
    selected = draw(choices, cfg["calibration"]["quotas"], cfg["seed"])
    if len(selected) != cfg["judge"]["calibration_size"]:
        raise ValueError("Incorrect calibration size")
    questions = dev_inputs(cfg, emb["question_ids"])[0].set_index("question_id").text
    texts = load_corpus(cfg).set_index("passage_id").text
    cases = []
    for pair in selected.itertuples():
        idx = pair.workload_id
        mask = context["masks"][pair.user_id]
        question = questions.at[pair.question_id]
        gold_ids = [p for p, r in context["relevant"][pair.question_id] if mask[r] and ids[r] == p]
        if not gold_ids or len(gold_ids) != work.iloc[idx].n_relevant_permitted:
            raise ValueError("Label mapping mismatch")
        item = dict(name=f"C{pair.sample_id+1:02d}", question=question,
                    gold=[texts.at[p] for p in sorted(gold_ids)], gold_ids=sorted(gold_ids))
        for name, rows in [("candidate", candidate), ("reference", reference)]:
            pids = permitted_ids(rows[idx], ids, mask)
            item[name] = dict(ids=pids, prompt=render(question, [texts.at[p] for p in pids]))
        cases.append(item)
    data = dict(split="dev", seed=cfg["seed"], settings=cfg["rag"], cases=cases,
                source_hash=manifest["artifact_hashes"]["topk.npz"])
    return data, selected


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    data, selected = export(cfg)
    root = REPO_ROOT / "data/rag/calibration"
    root.mkdir(parents=True, exist_ok=True)
    save_once(root / "inputs.json", pack(data))
    save_once(root / "selection.csv", selected.to_csv(index=False, lineterminator="\n").encode())
    print(sha(pack(data)), selected.groupby(["access_level", "question_type"]).size())
    print("Maximum lengths", [max(len(i[k]["prompt"]) for i in data["cases"]) for k in ["candidate","reference"]])
    print("Empty",sum(not i["candidate"]["ids"] for i in data["cases"]))
