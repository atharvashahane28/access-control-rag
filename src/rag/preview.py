"""Prepare a small development review with no model calls."""
import json
from operator import index

from src.config import REPO_ROOT, load_config, set_seed
from src.data import load_corpus
from src.postfilter import dev_inputs, input_signature, load_context


def permitted_ids(rows, ids, mask):
    if len(mask) != len(ids):
        raise ValueError("Misaligned permissions")
    selected = []
    for value in rows:
        row = index(value)
        if row == -1:
            continue
        if not 0 <= row < len(ids) or not mask[row]:
            raise ValueError("Invalid or forbidden passage")
        if ids[row] in selected:
            raise ValueError("Duplicate passage")
        selected.append(ids[row])
    return selected


def render(question, texts):
    template = (REPO_ROOT / "prompts/answer.txt").read_text(encoding="utf-8-sig").strip()
    payload = {"passages": dict(enumerate(texts, start=1)), "question": question}
    return template + "\n" + json.dumps(payload, ensure_ascii=False)


def examples(cfg):
    ctx = load_context(cfg, "dev", input_signature(cfg))
    ids = ctx["emb"]["passage_ids"]
    if ids != ctx["org"]["departments"].passage_id.tolist():
        raise ValueError("Department order differs from embedding order")
    queries, _ = dev_inputs(cfg, ctx["emb"]["question_ids"])
    questions = queries.set_index("question_id").text
    corpus = load_corpus(cfg).set_index("passage_id").text
    if not questions.index.is_unique or not corpus.index.is_unique:
        raise ValueError("Duplicate question or passage IDs")
    # Short contexts keep manual inspection manageable. Never use this for evaluation.
    used = set()
    for _, group in ctx["workload"].groupby(["access_level", "question_type"]):
        choices = []
        for pair in group.drop_duplicates("question_id").itertuples():
            if pair.question_id in used:
                continue
            rows = ctx["reference_rows"][pair.workload_id]
            pids = permitted_ids(rows, ids, ctx["masks"][pair.user_id])
            texts = [corpus.at[pid] for pid in pids]
            choices.append((sum(map(len, texts)), pair.workload_id, pair, pids, texts))
        _, _, pair, pids, texts = min(choices)
        used.add(pair.question_id)
        yield dict(workload_id=pair.workload_id, question_id=pair.question_id,
                   user_id=pair.user_id, access=pair.access_level, kind=pair.question_type,
                   passage_ids=pids, prompt=render(questions.at[pair.question_id], texts))


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    for example in examples(cfg):
        print(json.dumps(example))
