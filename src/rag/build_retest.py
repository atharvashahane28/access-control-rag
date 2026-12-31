"""Build the development retest from the frozen calibration setup."""
import json
from pathlib import Path
from src.config import REPO_ROOT, load_config
from src.rag.build_calibration import build
from src.rag.judge_v2 import sha


def notebook():
    nb = build(load_config())
    cells = nb["cells"]
    gpu = cells[8:10]
    del cells[8:]
    cells[0]["source"] = ["# Phi-4 v2.1 | Development retest only\nUse the original Professional Drive account and existing labels. Run sections 1-3 on a fresh A100. Only correctness is rescored. Keep one writer. Repeating resumes saved calls. For CPU review only, run 1 and 3 after completion."]
    def add(source, kind="code"):
        cell = dict(cell_type=kind, metadata={}, source=source.splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    code = Path(__file__).with_name("frozen_retest.py").read_text(encoding="utf8")
    code = "\n".join(line for line in code.splitlines() if not line.startswith("from ."))
    add(code)
    add(f'retest_version = "{sha(code.encode())}"\n' + """
base_folder, baseline = run(jobs, phi, private / "phi", version, review=True)
old_result = evaluate(cases, links, baseline)
old_stats, old_details = compare(labels, old_result, threshold)
verified(base_folder / sha(pack(labels)) / "decisions.csv", sha(csv_data(old_details)))
if len(cases) != 50 or len(jobs) != 246 or sum(j["metric"]=="correctness" for j in jobs) != 50:
    raise ValueError("Unexpected development sample")
cfg21 = dict(phi, rubric="2.1", max_new_tokens=384)
destination = private / "phi_retest_21"
print("Verified v2.0. 50 correctness calls plus at most one retry each. Reusing 196 other calls.")
""")
    cells.extend(gpu)
    add("folder, rows = retest(jobs, baseline, cfg21, destination, retest_version)")
    add("## 3 | Verify and compare\nOnly 25 correctness cases have human correctness labels. The 25 agreement decisions are unchanged controls. ERROR counts as a miss. U means the evidence cannot resolve the question. This is development feedback on reused labels, not independent validation.", "markdown")
    add("""folder, rows = retest(jobs, baseline, cfg21, destination, retest_version, review=True)
result = evaluate_retest(cases, links, rows)
stats, details = compare(labels, result, threshold)
report = folder / sha(pack(labels))
report.mkdir(exist_ok=True)
comparison = [dict(s, baseline_matches=b["matches"], baseline_errors=b["errors"],
                   change=s["matches"]-b["matches"]) for b,s in zip(old_stats,stats,strict=True)]
old_by_id = {d["decision"]:d for d in old_details}
for d in details:
    old = old_by_id[d["decision"]]
    d.update(previous_raw=old["raw"], previous_adjusted=old["adjusted"])
save(report / "decisions.csv", csv_data(details))
save(report / "agreement.csv", csv_data(comparison))
save(report / "audit.json", pack(dict(links=links, results=result, packet=identity, baseline=base_folder.name)))
for s in comparison:
    print(s["metric"], s["first"], s["second"], s["baseline_matches"], "->", s["matches"], "/", s["total"], "errors", s["errors"], "review" if s["review"] else "")
print("Retries", sum(len(r.get("attempts", []))==2 for r in rows))
print("Correctness errors", [r["name"] for r in result if r["raw"]["correctness"]=="ERROR"])
print("Review flags", [r["name"] for r in result if "review evidence conflict or error" in r["notes"]])
print("Saved development comparison", report)""")
    return nb


if __name__ == "__main__":
    target = REPO_ROOT / "notebooks/11_calibration_retest_21.ipynb"
    target.write_bytes(json.dumps(notebook(), ensure_ascii=False, indent=1).encode())
