"""Model-independent execution and CPU-only review for frozen Step 10 inputs."""
import csv
import hashlib
import io
import json
from pathlib import Path

from .pilot import load_generator
from .validation import validate_answer


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def save_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    tmp.replace(path)
    if sha(path.read_bytes()) != sha(data):
        raise IOError(f"Write failed: {path}")


def check_points(points, cfg):
    expected = {(s, k) for s in cfg["strategies"] for k in cfg["kinds"]}
    names = [p["name"] for p in points]
    if (len(points) != len(expected) or len(set(names)) != len(names)
            or "reference" in names or not all(names)
            or {(p["strategy"], p["kind"]) for p in points} != expected
            or len({p["topk_file"] for p in points}) != len(points)
            or any(not p["settings"] for p in points)):
        raise ValueError("Incomplete or duplicate Step 8 operating points")


def cache_key(context):
    return tuple(context["passage_ids"]), context["prompt"]


def preflight(bundle, sample, spec):
    for key, expected in spec.items():
        if bundle[key] != expected:
            raise ValueError(f"Unexpected {key}")
    if bundle["split"] != "test" or bundle["sample_sha256"] != sha(sample):
        raise ValueError("Wrong sample or split")
    check_points(bundle["points"], bundle["generation"])
    sources = ["reference"] + [p["name"] for p in bundle["points"]]
    rows = list(csv.DictReader(io.StringIO(sample.decode())))
    changed = {name: 0 for name in sources[1:]}
    calls = 0
    for row, pair in zip(rows, bundle["pairs"], strict=True):
        if any(str(pair[k]) != v for k, v in row.items()) or set(pair["contexts"]) != set(sources):
            raise ValueError("Sample or source mismatch")
        unique, questions = set(), set()
        for name in sources:
            ctx = pair["contexts"][name]
            ids = ctx["passage_ids"]
            payload = json.loads(ctx["prompt"].split("\n")[-1])
            if (len(set(ids)) != len(ids) or len(ids) > bundle["k"]
                    or list(payload["passages"]) != [str(i+1) for i in range(len(ids))]
                    or (name == "reference" and len(ids) != bundle["k"])):
                raise ValueError("Invalid context")
            unique.add(cache_key(ctx))
            questions.add(payload["question"])
        if len(questions) != 1:
            raise ValueError("Different questions within one pair")
        baseline = pair["contexts"]["reference"]["passage_ids"]
        for name in changed:
            changed[name] += pair["contexts"][name]["passage_ids"] != baseline
        calls += len(unique)
    if not rows:
        raise ValueError("Empty sample")
    return {"pairs": len(rows), "rows": len(rows)*len(sources), "calls": calls,
            "changed_ordered_passages": changed}


def read_inputs(root, spec):
    folder = Path(root) / "inputs"
    sample = (folder / "answer_sample.csv").read_bytes()
    if sha(sample) != spec["sample_sha256"]:
        raise ValueError("CSV checksum mismatch")
    if not all((folder / n).exists() for n in ("contexts.json", "contexts.sha256")):
        raise FileNotFoundError("Sample verified. Waiting for the Step 8 context export.")
    raw = (folder / "contexts.json").read_bytes()
    if sha(raw) != (folder / "contexts.sha256").read_text().strip():
        raise ValueError("Context checksum mismatch")
    bundle = json.loads(raw)
    stats = preflight(bundle, sample, spec)
    return bundle, stats


def generate_pair(pair, names, answer):
    cache, rows = {}, []
    for name in names:
        ctx = pair["contexts"][name]
        key = cache_key(ctx)
        reused = key in cache
        if not reused:
            response = answer(ctx["prompt"])
            if not response["answer"].strip():
                raise ValueError("Blank model output")
            cache[key] = name, response
        origin, response = cache[key]
        validation = validate_answer(response["answer"], len(ctx["passage_ids"]),
                                     response["reached_limit"])
        rows.append(dict(source=name, reused_from=origin if reused else None,
                         response=response, validation=validation))
    return rows


def execute(bundle, runs, version, *, review=False, factory=load_generator):
    fingerprint = sha(encode(bundle))
    folder = Path(runs) / sha(encode([fingerprint, version]))
    parts = folder / "pairs"
    if not review:
        parts.mkdir(parents=True, exist_ok=True)
    names = ["reference"] + [p["name"] for p in bundle["points"]]
    model = None

    def answer(prompt):
        nonlocal model
        if model is None:
            model = factory(bundle)
        return model(prompt)

    output, hashes = [], {}
    for index, pair in enumerate(bundle["pairs"], start=1):
        path = parts / f"{pair['sample_id']}.json"
        identity = sha(encode([pair, fingerprint, version]))
        if not path.exists():
            if review:
                raise FileNotFoundError(path)
            rows = generate_pair(pair, names, answer)
            save_once(path, encode(dict(identity=identity, rows=rows, checksum=sha(encode(rows)))))
        raw = path.read_bytes()
        saved = json.loads(raw)
        rows = saved["rows"]
        if (saved["identity"] != identity or saved["checksum"] != sha(encode(rows))
                or [r["source"] for r in rows] != names):
            raise ValueError(f"Invalid checkpoint {path}")
        hashes[path.name] = sha(raw)
        metadata = {k: v for k, v in pair.items() if k != "contexts"}
        for row in rows:
            output.append({**metadata, **pair["contexts"][row["source"]], **row})
        if index % bundle["generation"]["progress_interval"] == 0:
            print(f"{index}/{len(bundle['pairs'])} pairs verified", flush=True)
    table = b"".join(encode(r) + b"\n" for r in output)
    meta = {k: v for k, v in bundle.items() if k != "pairs"}
    meta.update(context_hash=fingerprint, code_hash=version, checkpoints=hashes,
                rows=len(output), answers_sha256=sha(table))
    for path, data in [(folder / "answers.jsonl", table), (folder / "meta.json", encode(meta))]:
        if review:
            if path.read_bytes() != data:
                raise ValueError(f"Output mismatch: {path}")
        else:
            save_once(path, data)
    return folder, output
