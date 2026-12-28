"""Join verified Step 10 rows to permitted gold and retain the v2 policy audit."""
import csv
import io
import json
from collections import Counter
from pathlib import Path

from .generation import execute, read_inputs
from .judge_v2 import load_model, pack, parse, prepare, request, save, sha, verified
from .retest import RULE_21, correctness_attempt, evaluate_retest
from .validation import validate_answer


def evidence_for(root, generation, spec, gold_hash):
    evidence = json.loads(verified(root / "inputs/gold.json", gold_hash))
    raw = verified(generation / "inputs/answer_sample.csv", spec["sample_sha256"])
    if evidence["split"] != "test" or evidence["sample_sha256"] != sha(raw):
        raise ValueError("Evidence belongs to another sample")
    records = evidence["records"]
    for row, item in zip(csv.DictReader(io.StringIO(raw.decode())), records, strict=True):
        if row != {k: str(v) for k, v in item["pair"].items()}:
            raise ValueError("Evidence alignment mismatch")
        if not item["gold"] or len(item["gold_ids"]) != len(item["gold"]) or len(set(item["gold_ids"])) != len(item["gold"]):
            raise ValueError("Invalid evidence")
    return records


def plan(generation, spec, generator_version, records, rubric):
    bundle, stats = read_inputs(generation, spec)
    folder, answers = execute(bundle, generation / "runs", generator_version, review=True)
    sources = ["reference"] + [p["name"] for p in bundle["points"]]
    cases, metadata = [], []
    stream = iter(answers)
    for item, pair in zip(records, bundle["pairs"], strict=True):
        ref, ref_ids = None, None
        for source in sources:
            row = next(stream)
            if row["source"] != source or any(row[k] != v for k, v in item["pair"].items()):
                raise ValueError("Answer alignment mismatch")
            ctx = pair["contexts"][source]
            payload = json.loads(ctx["prompt"].split("\n")[-1])
            response = row["response"]
            answer, ids = response["answer"], ctx["passage_ids"]
            if (payload["question"] != item["question"] or not answer.strip()
                    or validate_answer(answer, len(ids), response["reached_limit"]) != row["validation"]):
                raise ValueError("Invalid question, answer or validation metadata")
            name = f"{row['sample_id']}/{source}"
            cases.append(dict(name=name, question=item["question"], gold=item["gold"],
                              answer=answer, retrieved=list(payload["passages"].values()),
                              reference=ref))
            if source == "reference":
                ref, ref_ids = answer, ids
            metadata.append(dict(item["pair"], source=source, reused_from=row["reused_from"],
                                 passage_count=len(ids), ordered_change=ids != ref_ids,
                                 exact_overlap=len(set(ids) & set(ref_ids)) / len(ref_ids),
                                 relevance_recall=len(set(ids) & set(item["gold_ids"])) / len(item["gold_ids"]),
                                 abstained=row["validation"]["abstained"],
                                 generation_flags=row["validation"]["flags"]))
    if len(cases) != stats["rows"] or len(answers) != len(cases):
        raise ValueError("Unexpected answer count")
    jobs, links = prepare(cases, rubric, spec["seed"])
    # Repeated comparisons within one question use the same randomized primary order.
    primary = {}
    for link in links.values():
        if "agreement" in link:
            orders = (link["agreement"], link["reverse"])
            link["agreement"], link["reverse"] = primary.setdefault(tuple(sorted(orders)), orders)
    print("Verified answers", len(cases), "distinct judge calls", len(jobs),
          Counter(job["metric"] for job in jobs))
    return dict(cases=cases, metadata=metadata, jobs=jobs, links=links,
                generation_manifest=sha((folder / "meta.json").read_bytes()))


def full_calls(jobs, cfg, destination, identity, *, review, factory=load_model):
    if (cfg["rubric"], cfg["max_new_tokens"]) != ("2.1", 384):
        raise ValueError("Expected frozen rubric 2.1 and 384 output tokens")
    if any(j["rule"] != RULE_21 for j in jobs if j["metric"] == "correctness"):
        raise ValueError("Wrong correctness rubric")
    key = sha(pack([identity, jobs, cfg]))
    folder = Path(destination) / key
    if not review:
        folder.mkdir(parents=True, exist_ok=True)
    rows, infer = [], None
    for i, job in enumerate(jobs):
        path = folder / f"{i}.json"
        token = sha(pack([key, i, job]))
        if not review and not path.exists():
            if infer is None:
                infer = factory(cfg)
            attempts = (correctness_attempt(job, infer)["attempts"]
                        if job["metric"] == "correctness" else [infer(request(job))])
            save(path, pack(dict(identity=token, attempts=attempts, checksum=sha(pack(attempts)))))
        stored = json.loads(path.read_bytes())
        attempts = stored["attempts"]
        if stored["identity"] != token or stored["checksum"] != sha(pack(attempts)):
            raise ValueError(f"Bad checkpoint {path}")
        if job["metric"] == "correctness":
            # Replay validation only. Never regenerate a missing attempt on review.
            replay = iter(attempts)
            try:
                item = correctness_attempt(job, lambda _: next(replay))
            except StopIteration as exc:
                raise ValueError(f"Incomplete checkpoint {path}") from exc
            if len(item["attempts"]) != len(attempts):
                raise ValueError(f"Unexpected retry {path}")
            result, error = item["result"], item["error"]
        else:
            response, = attempts
            try:
                if response["truncated"]:
                    raise ValueError("Truncated")
                result, error = parse(response["raw"], job), None
            except ValueError as exc:
                result, error = None, str(exc)
        rows.append(dict(index=i, metric=job["metric"], result=result, error=error,
                         response=attempts[-1], attempts=attempts))
        if not review and (error or (i+1) % 10 == 0):
            print(i+1, "/", len(jobs), job["metric"], error or "ok", flush=True)
    table = b"".join(pack(row)+b"\n" for row in rows)
    meta = pack(dict(model=cfg, version=identity, jobs=sha(pack(jobs)), rows=len(rows),
                     table=sha(table), correctness_rule=sha(RULE_21.encode())))
    for name, data in (("judgments.jsonl", table), ("meta.json", meta)):
        if review:
            verified(folder / name, sha(data))
        else:
            save(folder / name, data)
    return folder, rows


def grade(batch, destination, phi, version, *, review=False, **options):
    # Tie resumable checkpoints to the exact generation run, inputs, code and policy.
    identity = sha(pack([version, batch["generation_manifest"], batch["links"]]))
    folder, rows = full_calls(batch["jobs"], phi, destination, identity, review=review, **options)
    results = evaluate_retest(batch["cases"], batch["links"], rows)
    scores, flat = [], []
    for meta, result in zip(batch["metadata"], results, strict=True):
        idx = batch["links"][result["name"]]
        scores.append(dict(meta, **result, job_indices=idx))
        record = {**meta, "generation_flags": "|".join(meta["generation_flags"]),
                  "notes": "|".join(result["notes"]), "changed": "|".join(result["changed"]),
                  "distinct_orders": result["distinct_orders"]}
        for mode in ("raw", "adjusted"):
            for metric in ("sufficiency", "correctness", "grounding", "agreement", "reverse"):
                value = result[mode].get(metric, "NA")
                record[mode + "_" + metric] = "U" if value is None else value
        flat.append(record)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flat)
    outputs = {"scores.jsonl": b"".join(pack(r) + b"\n" for r in scores),
               "scores.csv": stream.getvalue().encode()}
    summary = dict(version=version, generation_manifest=batch["generation_manifest"],
                   rows=len(scores), rubric=phi["rubric"], tasks=len(rows),
                   calls=sum(len(r["attempts"]) for r in rows),
                   retries=sum(len(r["attempts"])-1 for r in rows),
                   invalid_calls=sum(bool(r["error"]) for r in rows),
                   by_source=dict(Counter(r["source"] for r in scores)),
                   order_flags=sum("check order" in r["notes"] for r in scores),
                   files={n: sha(data) for n, data in outputs.items()},
                   raw_manifest=sha((folder / "meta.json").read_bytes()))
    outputs["scores_meta.json"] = pack(summary)
    for name, data in outputs.items():
        if review:
            verified(folder / name, sha(data))
        else:
            save(folder / name, data)
    print(folder, summary)
    return folder, scores
