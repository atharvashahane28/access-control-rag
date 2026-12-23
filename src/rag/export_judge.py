"""Prepare permission-checked grading evidence from the saved development pilot."""
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config, set_seed
from src.data import load_corpus
from src.postfilter import input_signature, load_context, dev_inputs
from src.rag.generation import encode, save_once, sha
from src.rag.preview import permitted_ids, render


def export(cfg):
    base = REPO_ROOT / "data/rag/pilot"
    raw = (base / "pilot.json").read_bytes()
    pilot = json.loads(raw)
    version = sha(Path(__file__).with_name("pilot.py").read_bytes())
    ctx = load_context(cfg, "dev", input_signature(cfg))
    ids = ctx["emb"]["passage_ids"]
    if ids != ctx["org"]["departments"].passage_id.tolist() or pilot["split"] != "dev":
        raise ValueError("Invalid department mapping or split")
    queries, _ = dev_inputs(cfg, ctx["emb"]["question_ids"])
    questions = queries.set_index("question_id").text
    texts = load_corpus(cfg).set_index("passage_id").text
    records, gold = {}, {}
    for case in pilot["cases"]:
        wid, variant = case["workload_id"], case["variant"]
        name = f"{wid}_{variant}.json"
        data = (base / "verified" / name).read_bytes()
        result = json.loads(data)
        if (name in records or result["case"] != case or result["input_sha256"] != sha(raw)
                or result["runner_sha256"] != version or not result["answer"].strip()
                or any(result[k] != pilot[k] for k in ("split", "settings", "seed"))):
            raise ValueError(f"Stale or duplicate pilot answer {name}")
        pair = ctx["workload"].iloc[wid]
        if (pair.workload_id, pair.question_id, pair.user_id) != (wid, case["question_id"], case["user_id"]):
            raise ValueError("Workload mismatch")
        mask = ctx["masks"][pair.user_id]
        allowed = permitted_ids(ctx["reference_rows"][wid], ids, mask)
        count = {"reference": len(allowed), "empty": 0,
                 "short": pilot["settings"]["pilot_short_count"]}[variant]
        pids = allowed[:count]
        if pids != case["passage_ids"] or render(questions.at[pair.question_id],
                                                [texts.at[p] for p in pids]) != case["prompt"]:
            raise ValueError(f"Unexpected evidence in {name}")
        relevant = [p for p, row in ctx["relevant"][pair.question_id] if mask[row] and ids[row] == p]
        if not relevant or len(relevant) != pair.n_relevant_permitted:
            raise ValueError("Permitted labelled evidence mismatch")
        gold[str(wid)] = {p: texts.at[p] for p in relevant}
        records[name] = sha(data)
    return dict(split="dev", seed=cfg["seed"], judge=cfg["judge"], files=records, gold=gold,
                run=sha(raw + version.encode()))


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    target = REPO_ROOT / "data/rag/judge_pilot"
    target.mkdir(parents=True, exist_ok=True)
    data = encode(export(cfg))
    save_once(target / "evidence.json", data)
    print(target, sha(data))
