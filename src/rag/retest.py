"""Development-only Phi-4 correctness retest. Keep v2 reproducible."""
from .judge_v2 import evaluate, load_model, pack, parse, request, save, sha, verified
import json

RULE_21 = """Use only the G passages. Ignore citation numbers in the candidate.
First decide whether the evidence itself resolves the core question, independently
of the candidate. If not, return JSON null for score with empty evidence_ids.
Otherwise identify the required conclusion, essential conditions and requested
subparts. Compare each to the candidate. Apply the first matching rule:
0: central error, no substantive correct answer, or refusal even with explanation.
1: a substantive correct part but missing a material condition, reason or requested
part, or adding a minor unsupported claim. A plausible generalization is not enough for 2.
2: all essential parts supported, qualifications preserved, no material unsupported
claims. Do not require incidental detail or matching wording.
Example: G1 permits a refund only within 30 days. Asked whether and when refunds
are possible, 'never' earns 0, 'yes' earns 1, 'yes within 30 days' earns 2.
If G1 only discusses shipping, the score is null regardless of the answer.
For every numeric score including 0 cite at least one supplied G label that
supports or corrects the answer. Use one reason of at most 12 words.
Return compact JSON with score, evidence_ids, then reason. No code fences."""


def correctness_attempt(job, infer):
    attempts = []
    prompt = request(job)
    for attempt in range(2):
        response = infer(prompt)
        attempts.append(response)
        try:
            if response["truncated"]:
                raise ValueError("Truncated")
            result = parse(response["raw"], job)
            if result["score"] is None and result["evidence_ids"]:
                raise ValueError("Expected empty labels for null")
            return dict(attempts=attempts, error=None, result=result)
        except ValueError as exc:
            error = str(exc)
            prompt = ('Format retry. Return ONLY valid JSON. Use a five-word reason. '
                      'Finish the object. Include a valid G label for every numeric score. '
                      'Use null and [] only for unresolved evidence.\n' + request(job))
    return dict(attempts=attempts, error=error, result=None)


def retest(jobs, baseline, cfg, root, version, *, review=False, factory=load_model):
    if len(jobs) != len(baseline):
        raise ValueError("Incomplete baseline")
    folder = root / sha(pack([version, jobs, cfg, baseline, RULE_21]))
    if not review:
        folder.mkdir(parents=True, exist_ok=True)
    rows, infer = list(baseline), None
    for i, old in enumerate(jobs):
        if old["metric"] != "correctness":
            continue
        job = dict(old, rule=RULE_21)
        key = sha(pack([folder.name, i, job]))
        path = folder / f"{i}.json"
        if not review and not path.exists():
            if infer is None:
                infer = factory(cfg)
            item = correctness_attempt(job, infer)
            save(path, pack(dict(key=key, item=item, checksum=sha(pack(item)))))
        record = json.loads(path.read_bytes())
        item = record["item"]
        if record["key"] != key or record["checksum"] != sha(pack(item)):
            raise ValueError(f"Invalid checkpoint {i}")
        rows[i] = dict(index=i, metric="correctness", **item)
        if not review:
            print(i, len(item["attempts"]), item["error"] or "ok", flush=True)
    table = b"".join(pack(row)+b"\n" for row in rows)
    for name, content in (("combined.jsonl", table), ("meta.json", pack(dict(
            version=version, model=cfg, baseline=sha(pack(baseline)), table=sha(table),
            revised_metric="correctness", reused_metrics=["agreement", "grounding", "sufficiency"])))):
        if review:
            verified(folder / name, sha(content))
        else:
            save(folder / name, content)
    return folder, rows


def evaluate_retest(cases, links, rows):
    results = evaluate(cases, links, rows)
    for r in results:
        raw = r["raw"]
        c, s = raw["correctness"], raw["sufficiency"]
        r["adjusted"]["correctness"] = c
        r["changed"] = [k for k in r["changed"] if k != "correctness"]
        if "ERROR" in (c, s) or (s == 0) != (c is None):
            r["notes"] = sorted(set(r["notes"]) | {"review evidence conflict or error"})
    return results
