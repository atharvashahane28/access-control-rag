"""Package the tested judge and pinned pilot inputs into a Colab notebook."""
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config, set_seed
from src.rag.judge import digest


def build(evidence_hash, rubric_hash):
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, source=text.splitlines(True), metadata={})
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """# Step 11 · Can we trust the judge?
**Mistral NeMo Instruct 2407 / FiQA development pilot / rubric v1.0**

Start with sections 1–2 on CPU. Inspect the evidence and write down your own ratings before looking at model scores. For inference choose a fresh A100, rerun sections 1–2 and continue through section 5. Keep one writer active. A connected GPU can use compute units while idle. After saving, allow Drive to sync and disconnect. To verify from CPU, run 1, 2 and 5 only.

Seven reference answers and two controls yield nine correctness checks, nine grounding checks and four agreement calls. The latter cover two comparisons in both orders. These examples test the rubric and plumbing. They cannot establish judge reliability.""")
    add("markdown", "## 1 · Mount Professional Drive and load the evaluator\nThe following code is embedded for reproducibility. Run it unchanged. No model weights are needed yet.")
    add("code", '''from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
project = Path("/content/drive/MyDrive/CSC2508 - Access Control RAG")
root = project / "11 - Judge pilot"''')
    source = Path(__file__).with_name("judge.py").read_text(encoding="utf8")
    add("code", source)
    add("markdown", """## 2 · Verify inputs and inspect a blind judgment
Correctness sees only permitted labelled evidence. Grounding sees only retrieved passages. Agreement sees two anonymous answers. Open the rubric in the Step 11 folder and change preview_index to inspect another task.""")
    add("code", f'''ready = False
version = "{digest(source.encode())}"
bundle = json.loads(read_verified(root / "inputs/evidence.json", "{evidence_hash}"))
rubric = read_verified(root / "judge_rubric.md", "{rubric_hash}").decode("utf8")
originals = project / "09 - Generation pilot" / "runs" / bundle["run"]
jobs = list(tasks(bundle, originals, rubric))
from collections import Counter
print(len(bundle["files"]), "verified answers", Counter(j["metric"] for j in jobs))
print(bundle["judge"])
ready = True''')
    add("code", '''preview_index = 0
print(prompt(jobs[preview_index]))''')
    add("markdown", """## 3 · Prepare a fresh A100 runtime
The model uses BF16 with greedy decoding. Keep the generator unloaded. If Colab requests a restart after installation, restart, rerun 1–2 and continue at 4.""")
    add("code", '''if not ready:
    raise RuntimeError("Verify the inputs first")
%pip install -q transformers==4.57.3 accelerate==1.12.0
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime")
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info()[0] / 2**30, "GiB free")''')
    add("markdown", """## 4 · Run or resume the judge
This cell uses the GPU. The first uncached call downloads the weights. Each call is saved individually. Errors in JSON or labels remain visible for inspection. A new prompt, rubric or model version produces a new run folder.""")
    add("code", '''if not ready:
    raise RuntimeError("Verify the inputs first")
folder, rows = run_jobs(jobs, bundle, root / "runs", version)
print("Saved", len(rows), "records in", folder)''')
    add("markdown", """## 5 · Verify saved judgments and inspect disagreements
Only primary orders count. N/A marks reference self-comparisons. Null means the permitted labels could not resolve correctness. ERROR means the judge output failed validation. Inspect explanations and evidence before trusting a score.""")
    add("code", '''if not ready:
    raise RuntimeError("Verify inputs first")
folder, rows = run_jobs(jobs, bundle, root / "runs", version, review=True)
def score(row):
    if row["error"]:
        return "ERROR"
    value = row["result"]["score"]
    return "null" if value is None else str(value)

index = {(r["case"], r["metric"], r["order"]): score(r) for r in rows}
print("Case | correctness | grounding | agreement | reversed")
for case in sorted(bundle["files"]):
    values = [index.get((case, m, "primary"), "N/A") for m in ("correctness","grounding","agreement")]
    reverse = index.get((case, "agreement", "reverse"), "N/A")
    print(case, *values, reverse, "REVIEW ORDER" if values[-1] != reverse else "", sep=" | ")
for metric in ("correctness", "grounding", "agreement"):
    print(metric, Counter(score(r) for r in rows if r["metric"] == metric and r["order"] == "primary"))
print("Errors including reverse calls", sum(bool(r["error"]) for r in rows))
print("Inference seconds excluding model load", round(sum(r["response"]["seconds"] for r in rows), 1))
for i, r in enumerate(rows):
    print(i, r["case"], r["metric"], r["order"], r["result"] or (r["error"], r["response"]["raw"]))''')
    add("code", '''review_index = 0
print(prompt(jobs[review_index]))
print("Judge response", rows[review_index]["response"]["raw"])''')
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    hashes = [digest((REPO_ROOT / f).read_bytes()) for f in
              ["data/rag/judge_pilot/evidence.json", "results/judge_rubric.md"]]
    target = REPO_ROOT / "notebooks/11_judge_pilot.ipynb"
    target.write_bytes(json.dumps(build(*hashes), indent=1, ensure_ascii=False).encode())
