"""Package the original generator, chosen judge and independent forms for Colab."""
import json
from pathlib import Path
from src.config import REPO_ROOT, load_config, set_seed
from src.rag.judge_v2 import sha
from src.rag.calibration import RATERS


def build(cfg):
    root = Path(__file__).parent
    def source(name):
        return (root / name).read_text(encoding="utf8")
    modules = [source("pilot.py").split("def run(")[0], source("judge_v2.py"),
               "\n".join(line for line in source("calibration.py").splitlines() if not line.startswith("from ."))]
    cells = []
    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    base, v = cfg["judge"], cfg["judge_v2"]
    phi = dict(model=v["challenger"], revision=v["revision"], seed=cfg["seed"],
               min_free_gib=v["min_free_gib"], max_new_tokens=base["max_new_tokens"],
               max_prompt_tokens=base["max_prompt_tokens"], rubric=v["rubric_version"],
               transformers=v["transformers"], accelerate=v["accelerate"])
    inputs = REPO_ROOT / "data/rag/calibration/inputs.json"
    rubric = (REPO_ROOT / "results/judge_rubric_v2.md").read_text(encoding="utf8")
    packets = []
    for name in RATERS:
        html = (REPO_ROOT / "calibration" / f"{name}_50.html").read_text(encoding="utf8")
        packets.append(json.loads(html.split('id="payload">')[1].split("</script>")[0]))
    packet = packets[0]
    if any(p["id"] != packet["id"] for p in packets):
        raise ValueError("Mismatched reviewer forms")
    assignment = {entry["id"]: metric for metric, page in packet["pages"].items() for entry in page}
    version = sha("\n".join(modules).encode())
    add("markdown", """# Independent calibration · 50 decisions per reviewer
Use the two committed _50.html forms. After both reviewers finish, put Patricio_50_final.json and Atharva_50_final.json in private. Run the CPU checks first, then use an A100. The original Qwen checkpoints must remain in private/qwen. No regeneration is needed.""")
    add("markdown","## 1 · Connect the Professional account and load the frozen code")
    add("code",'''from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
root = Path("/content/drive/MyDrive/CSC2508 - Access Control RAG/11.3 - Human calibration")
private = root / "private"''')
    for m in modules:
        add("code",m)
    add("code",f'''version = "{version}"
phi = {phi!r}
threshold = {base["min_agreement"]!r}
data = json.loads(verified(root / "inputs/inputs.json", "{sha(inputs.read_bytes())}"))
rubric = {rubric!r}
assignment = {assignment!r}
identity = "{packet['id']}"
expected = "{packet['original']}"
print(len(data["cases"]), "verified development cases")''')
    add("code",'''def no_regeneration(_):
    raise RuntimeError("Restore the original Qwen checkpoints before scoring.")
cases = generate_cases(data, private / "qwen", factory=no_regeneration)
jobs, links = prepare(cases, rubric, data["seed"])
if sha(pack([cases, RULES, links, jobs])) != expected:
    raise ValueError("The answers differ from the original packets")
labels = {name: read_labels(private, name, identity, assignment) for name in RATERS}
print("Both 50-decision sets verified")''')
    add("markdown","## 2 · GPU preparation\nIf Colab requests a restart, restart and repeat section 1 before continuing.")
    add("code",f'''%pip install -q transformers=={v["transformers"]} accelerate=={v["accelerate"]}
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select an A100 runtime")
print(torch.cuda.get_device_name())''')
    add("code", '''folder, rows = run(jobs, phi, private / "phi", version)''')
    add("markdown","""## 3 · Compare independent decisions
Report each dimension separately. U is a legitimate unscorable label. ERROR is an invalid model result and counts as a miss. Compare both raw Phi-4 and policy-adjusted scores. Review disagreements only after preserving the originals. The 80% threshold is a review trigger. These deliberately challenging cases do not estimate test accuracy.""")
    add("code",'''folder, rows = run(jobs, phi, private / "phi", version, review=True)
result = evaluate(cases, links, rows)
stats, decisions = compare(labels, result, threshold)
report = folder / sha(pack(labels))
report.mkdir(exist_ok=True)
save(report / "agreement.csv", csv_data(stats))
save(report / "decisions.csv", csv_data(decisions))
save(report / "audit.json", pack(dict(links=links, results=result, packet=identity)))
for s in stats:
    print(s["metric"], s["first"], "vs", s["second"], s["matches"], "/", s["total"],
          f'{s["agreement"]:.0%}', "review" if s["review"] else "", "errors", s["errors"])
print("Saved", report)''')
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    target = REPO_ROOT / "notebooks/11_calibration_50.ipynb"
    target.write_bytes(json.dumps(build(cfg), ensure_ascii=False, indent=1).encode())
