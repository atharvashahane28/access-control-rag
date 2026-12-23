"""Export verified development contexts locally for the Colab pilot."""
import hashlib
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config, set_seed
from src.rag.preview import examples, render


def cases(cfg):
    records = list(examples(cfg))
    for record in records:
        yield dict(record, variant="reference")
    settings = cfg["rag"]
    source = next(r for r in records if r["workload_id"] == settings["pilot_short_workload"])
    payload = json.loads(source["prompt"].split("\n")[-1])
    for variant, count in [("short", settings["pilot_short_count"]), ("empty", 0)]:
        yield dict(source, variant=variant, passage_ids=source["passage_ids"][:count],
                   prompt=render(payload["question"], list(payload["passages"].values())[:count]))


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    root = REPO_ROOT / "data/rag/pilot"
    root.mkdir(parents=True, exist_ok=True)
    data = {"split": "dev", "seed": cfg["seed"], "settings": cfg["rag"],
            "cases": list(cases(cfg))}
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode()
    target = root / "pilot.json"
    if target.exists() and target.read_bytes() != raw:
        raise FileExistsError("Preserve existing pilot and version new inputs separately")
    if not target.exists():
        target.write_bytes(raw)
    print(target, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
