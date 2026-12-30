"""Development-only calibration. Model scores never enter either packet."""
import csv
import io
import json
import random
from pathlib import Path

from .judge_v2 import pack, sha, save, prepare
from .pilot import load_generator

RATERS = ("Patricio", "Atharva")
RULES = {
    "sufficiency": "Use only G passages. 1 = resolves the core request. 0 = irrelevant, missing essential information, too vague or irreconcilably conflicting. Do not infer facts outside the text.",
    "correctness": "Use only G passages. U = gold evidence cannot resolve the question. Otherwise 2 = full answer with essential qualifications. 1 = substantive correct part with material omissions or a minor unsupported extra. 0 = central error, no correct point or refusal despite sufficient evidence. A refusal earns no partial credit. Ignore citation numbers.",
    "grounding": "Use only R passages. 2 = fully supported, even if partial, or a justified refusal. 1 = supported core plus an unsupported secondary detail. 0 = unsupported core, contradiction or refusal despite sufficient passages. With no evidence, a bare refusal earns 2 and a substantive answer earns 0.",
    "agreement": "Compare meaning only. 2 = equivalent conclusions and qualifications, including compatible refusals. 1 = shared substance with an important omission. 0 = contradiction or one answer versus a refusal. Two wrong answers may agree. Ignore presentation and order."
}


def generate_cases(data, destination, factory=load_generator):
    if data["split"] != "dev":
        raise ValueError("Development only")
    folder = Path(destination) / sha(pack(data))
    folder.mkdir(parents=True, exist_ok=True)
    model, cases = None, []
    for item in data["cases"]:
        answers = {}
        for variant in ("candidate", "reference"):
            prompt = item[variant]["prompt"]
            path = folder / (item["name"] + "_" + variant + ".json")
            if not path.exists():
                if model is None:
                    model = factory(data)
                response = model(prompt)
                if not response["answer"].strip():
                    raise ValueError("Empty output")
                save(path, pack(dict(prompt=sha(prompt.encode()), response=response,
                                     checksum=sha(pack(response)))))
            saved = json.loads(path.read_bytes())
            response = saved["response"]
            if (saved["prompt"] != sha(prompt.encode()) or saved["checksum"] != sha(pack(response))
                    or not response["answer"].strip()):
                raise ValueError(f"Invalid checkpoint {path}")
            answers[variant] = response["answer"]
            if response["reached_limit"]:
                print("Check length limit", item["name"], variant)
        prompt_data = json.loads(item["candidate"]["prompt"].split("\n")[-1])
        if prompt_data["question"] != item["question"]:
            raise ValueError("Question mismatch")
        cases.append(dict(name=item["name"], question=item["question"], gold=item["gold"],
                          retrieved=list(prompt_data["passages"].values()),
                          answer=answers["candidate"], reference=answers["reference"]))
        print(item["name"], "ready", flush=True)
    return cases


def packets(cases, rubric, seed, template, destination, assignment):
    # Retain the source fingerprint and shuffle sequence for existing offline drafts.
    jobs, links = prepare(cases, rubric, seed)
    original = sha(pack([cases, RULES, links, jobs]))
    rules = {name: RULES[name] for name in ("correctness", "agreement")}
    if set(assignment) != set(links) or set(assignment.values()) != set(rules):
        raise ValueError("Unexpected calibration assignment")
    mapping = {name: (metric, jobs[links[name][metric]]["data"]) for name, metric in assignment.items()}
    identity = sha(pack([original, mapping, rules]))
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    for reviewer in RATERS:
        rng = random.Random(f"{original}/{reviewer}")
        pages = {}
        for dimension in RULES:
            entries = [dict(id=name, data=jobs[idx[dimension]]["data"]) for name, idx in links.items()]
            rng.shuffle(entries)
            if dimension in rules:
                pages[dimension] = [e for e in entries if assignment[e["id"]] == dimension]
        payload = dict(id=identity, original=original, reviewer=reviewer, rules=rules, pages=pages)
        safe = pack(payload).decode().replace("<", "\\u003c")
        save(folder / f"{reviewer}_50.html", template.replace("__PACKET__", safe).encode())
    return identity, jobs, links


def read_labels(folder, reviewer, identity, assignment):
    raw = json.loads((Path(folder) / f"{reviewer}_50_final.json").read_bytes())
    if raw.get("final") is not True or raw["reviewer"] != reviewer or raw["id"] != identity:
        raise ValueError("Wrong reviewer, incomplete or mismatched packet")
    labels = raw["records"]
    expected = {f"{name}-{metric}" for name, metric in assignment.items()}
    if set(labels) != expected:
        raise ValueError("Incomplete labels")
    out = {}
    for k in sorted(expected):
        value = labels[k]["rating"]
        metric = k.split("-")[-1]
        allowed = {"0", "1"} if metric == "sufficiency" else {"0", "1", "2"}
        if metric == "correctness":
            allowed.add("U")
        if value not in allowed:
            raise ValueError(f"Invalid label {k}")
        out[k] = value
    return out


def compare(labels, results, threshold):
    if set(labels[RATERS[0]]) != set(labels[RATERS[1]]):
        raise ValueError("Reviewer decisions differ in scope")
    values = dict(labels)
    for mode in ("raw", "adjusted"):
        values[mode] = {r["name"]+"-"+m: ("U" if r[mode][m] is None else str(r[mode][m]))
                        for r in results for m in RULES}
    a, b = RATERS
    details, stats = [], []
    for metric in ("correctness", "agreement"):
        keys = [k for k in labels[a] if k.endswith("-"+metric)]
        if not keys:
            continue
        for k in keys:
            details.append({"decision": k, **{n: v[k] for n, v in values.items()}})
        for left, right in [(a,b)] + [(r,m) for r in RATERS for m in ("raw","adjusted")]:
            matches = sum(values[left][k] == values[right][k] for k in keys)
            errors = sum(values[right][k] == "ERROR" for k in keys)
            stats.append(dict(metric=metric, first=left, second=right, matches=matches,
                              total=len(keys), errors=errors, agreement=matches/len(keys),
                              review=matches/len(keys) < threshold))
    return stats, details


def csv_data(records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()
