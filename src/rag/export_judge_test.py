"""Export only permitted relevance labels for the frozen Step 10 sample on CPU."""
from src.config import load_config
from src.data import load_corpus, load_queries
from src.postfilter import input_signature, load_context
from src.rag.generation import encode, save_once, sha
from src.rag.sample import expanded_sample


def permitted_gold(relevant, ids, mask, expected):
    if len(mask) != len(ids):
        raise ValueError("Misaligned permission mask")
    selected = []
    for pid, row in relevant:
        if not 0 <= row < len(ids) or ids[row] != pid:
            raise ValueError("Relevance mapping mismatch")
        if mask[row]:
            selected.append(pid)
    if not selected or len(selected) != expected or len(set(selected)) != expected:
        raise ValueError("Incorrect permitted label count")
    return sorted(selected)


def export(cfg):
    if cfg["dataset"]["split"] != "test":
        raise ValueError("Expected test workload")
    context = load_context(cfg, "test", input_signature(cfg))
    work = context["workload"]
    sample = expanded_sample(work, cfg)
    raw = (cfg["paths"]["results_dir"] / "answer_sample.csv").read_bytes()
    if sample.to_csv(index=False, lineterminator="\n").encode() != raw:
        raise ValueError("Frozen sample mismatch")
    ids = context["emb"]["passage_ids"]
    if ids != context["org"]["departments"].passage_id.tolist():
        raise ValueError("Department order mismatch")
    texts = load_corpus(cfg).set_index("passage_id").text
    questions = load_queries(cfg).set_index("question_id").text
    if not texts.index.is_unique or not questions.index.is_unique:
        raise ValueError("Duplicate passage or question")
    records = []
    for pair in sample.to_dict("records"):
        qid, uid = pair["question_id"], pair["user_id"]
        entry = work.iloc[pair["workload_id"]]
        if (entry.question_id, entry.user_id) != (qid, uid):
            raise ValueError("Workload mismatch")
        gold = permitted_gold(context["relevant"][qid], ids, context["masks"][uid],
                              entry.n_relevant_permitted)
        records.append(dict(pair=pair, question=questions.at[qid], gold_ids=gold,
                            gold=[texts.at[p] for p in gold]))
    return dict(split="test", sample_sha256=sha(raw), records=records)


if __name__ == "__main__":
    cfg = load_config()
    folder = cfg["paths"]["data_dir"] / "rag/judge_test_600"
    folder.mkdir(exist_ok=True, parents=True)
    evidence = export(cfg)
    save_once(folder / "gold.json", encode(evidence))
    print(len(evidence["records"]), "verified pairs", sha(encode(evidence)))
