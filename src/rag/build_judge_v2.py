"""Build the Step 11 v2 Colab notebook from versioned local sources."""
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config, set_seed
from src.rag.judge_v2 import sha


def build(cfg):
    base, v2 = cfg["judge"], cfg["judge_v2"]
    common = dict(seed=cfg["seed"], min_free_gib=v2["min_free_gib"],
                  max_new_tokens=base["max_new_tokens"], max_prompt_tokens=base["max_prompt_tokens"],
                  rubric=v2["rubric_version"], transformers=v2["transformers"], accelerate=v2["accelerate"])
    models = {"Mistral": dict(common, model=base["model"], revision=base["revision"]),
              "Phi-4": dict(common, model=v2["challenger"], revision=v2["revision"])}
    source = Path(__file__).with_name("judge_v2.py").read_text(encoding="utf8")
    rubric = (REPO_ROOT / "results/judge_rubric_v2.md").read_text(encoding="utf8")
    groups = json.loads((REPO_ROOT / "results/judge_controls.json").read_bytes())
    checksum = sha((REPO_ROOT / "data/rag/judge_pilot/evidence.json").read_bytes())
    cells = []

    def cell(kind, text):
        item = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind == "code":
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    cell("markdown", """# Step 11 v2 · Mistral NeMo vs Microsoft Phi-4
**Nine development answers · 13 synthetic controls · two blinded judges**

Run sections 1 and 2 on CPU to verify the inputs. For both models use a fresh A100 and run from the top. Section 4 loads one model at a time. If interrupted, restart and run again to resume. Keep one writer active. For CPU-only review after Drive sync, run 1, 2 and 5. The original Step 9 and Step 11 folders must remain in place.

Success means fewer rubric violations and more matches on held-out-style diagnostic examples. Neither model is a validated human substitute. Keep development results separate from test scoring.""".replace("held-out-style diagnostic examples", "synthetic controls"))
    cell("markdown", "## 1 · Load Drive and evaluation code\nUse the Professional account. All inference happens inside Colab. The notebook embeds the v2 code and controls.")
    cell("code", '''from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
project = Path("/content/drive/MyDrive/CSC2508 - Access Control RAG")
root = project / "11 v2 - Judge comparison"''')
    cell("code", source)
    cell("markdown", """## 2 · Verify and preview
The key is used only after scoring. Identical model requests are deduplicated, including gold sufficiency decisions. Both judges receive the same task text using their own chat templates. Inspect a request below before spending units.""")
    cell("code", f'''ready = False
models = {models!r}
version = "{sha(source.encode())}"
rubric = {rubric!r}
groups = {groups!r}
bundle = json.loads(verified(project / "11 - Judge pilot/inputs/evidence.json", "{checksum}"))
originals = project / "09 - Generation pilot/runs" / bundle["run"]
real = cases_from_drive(bundle, originals)
controls, key = controls_and_key(groups)
cases = real + controls
jobs, links = prepare(cases, rubric, bundle["seed"])
from collections import Counter
print(len(real), "real answers and", len(controls), "controls")
print(len(jobs), "calls per model", Counter(j["metric"] for j in jobs))
print("Task digest", sha(pack(jobs)))
ready = True''')
    cell("code", '''preview_index = 0
print(request(jobs[preview_index]))''')
    cell("markdown", """## 3 · Install on a fresh A100
Keep the generator unloaded. Allow approximately 55 GB of free local disk for both sets of weights. After a requested package restart rerun 1 and 2, then 4. To run separately, set selected to a single model name in a list and use a fresh runtime for the other.""")
    cell("code", f'''if not ready:
    raise RuntimeError("Verify inputs first")
%pip install -q transformers=={v2["transformers"]} accelerate=={v2["accelerate"]}
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select a fresh A100")
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info()[0]/2**30, "GiB free")''')
    cell("markdown", """## 4 · Run or resume
This section uses GPU compute units. Completed calls are read back from private Drive checkpoints. If the second model runs out of memory, start a fresh runtime and select only Phi-4. After both finish, verify Drive sync and disconnect the GPU.""")
    cell("code", '''import gc, torch
selected = ["Mistral", "Phi-4"]
if not ready:
    raise RuntimeError("Verify inputs first")
for name in selected:
    gc.collect()
    torch.cuda.empty_cache()
    print(name, "starting")
    folder, records = run(jobs, models[name], root / "runs", version)
    print(folder, "raw errors", sum(bool(r["error"]) for r in records))
    del records
    gc.collect()
    torch.cuda.empty_cache()''')
    cell("markdown", """## 5 · Compare saved runs on CPU
Raw scores measure the judges. Adjusted scores measure the complete policy. Compare raw matches first, with errors counting as misses. Null is a legitimate correctness outcome. Check reversal disagreements and invalid comparisons separately. Identical A and B inputs are excluded from order sensitivity. The 13 controls share scenarios, so these are diagnostic counts. No automatic winner is selected.

A report is written alongside each complete run. Shared calls count once for runtime and parser failures. Each control contributes once per dimension, including shared gold checks.""")
    cell("code", '''if not ready:
    raise RuntimeError("Verify inputs first")
reports, details = {}, {}
for name, cfg in models.items():
    try:
        folder, rows = run(jobs, cfg, root / "runs", version, review=True)
    except FileNotFoundError as exc:
        print(name, "incomplete or awaiting Drive sync", exc.filename)
        continue
    result = evaluate(cases, links, rows)
    stats = summary(result, key)
    stats["errors"] = sum(bool(r["error"]) for r in rows)
    stats["inference_seconds"] = sum(r["response"]["seconds"] for r in rows)
    stats["unique_calls"] = len(rows)
    unique = {links[n]["sufficiency"]: key[n]["sufficiency"] for n in key}
    stats["unique_sufficiency_controls"] = dict(total=len(unique), matches=sum(
        rows[i]["error"] is None and rows[i]["result"]["score"] == target
        for i, target in unique.items()))
    stamp = sha(pack([key, links, version]))
    save(folder / ("comparison_" + stamp + ".json"),
         pack(dict(stats=stats, cases=result, links=links, expected=key, model=cfg)))
    reports[name] = {r["name"]: r for r in result}
    details[name] = rows
    print(name, json.dumps(stats, indent=2))
    for i, row in enumerate(rows):
        if row["error"]:
            print("Invalid call", i, row["error"], row["response"]["raw"])''')
    cell("code", '''for c in cases:
    name = c["name"]
    print("\\n", name, "expected", key.get(name, "unlabelled pilot"))
    for model, report in reports.items():
        entry = report[name]
        print(model, "raw", entry["raw"], "adjusted", entry["adjusted"],
              "overrides", entry["changed"], entry["notes"])
    if len(reports) == len(models):
        print("Raw differences", [m for m in links[name] if len({r[name]["raw"][m] for r in reports.values()}) > 1])''')
    cell("markdown", "### Inspect an individual call\nChange the example or dimension below. Compare both explanations to the exact evidence. Inspect all overrides and invalid outputs before calibration.")
    cell("code", '''example = "18780_empty.json"
dimension = "agreement"
i = links[example][dimension]
print(request(jobs[i]))
for name, rows in details.items():
    print(name, rows[i]["response"]["raw"])''')
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    target = REPO_ROOT / "notebooks/11_v2_judge_comparison.ipynb"
    target.write_bytes(json.dumps(build(cfg), ensure_ascii=False, indent=1).encode())
