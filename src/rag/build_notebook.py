"""Build a self-contained Colab notebook from the tested runner modules."""
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config, set_seed
from src.rag.generation import sha


def build(cfg):
    cells = []

    def md(text):
        cells.append(dict(cell_type="markdown", metadata={}, source=text.splitlines(True)))

    def code(text):
        cells.append(dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                          source=text.splitlines(True)))

    spec = dict(settings=cfg["rag"], generation=cfg["generation"], seed=cfg["seed"],
                split="test", k=cfg["retrieval"]["k"],
                sample_sha256=sha((cfg["paths"]["results_dir"] / "answer_sample.csv").read_bytes()))
    md("""# Permission-aware RAG · Full generation
**Step 10 · 600 test pairs · 7 sources per pair**

Start on CPU with the Professional account. Run sections 1 and 2 first. The sample alone is enough to check the CSV. The full preflight needs both context files from the Step 8 handoff. Wait for a successful check before choosing a GPU.

To resume on a fresh GPU runtime, run sections 1–4. For read-only review run sections 1, 2 and 5 on CPU. Keep a single writer per run. Disconnect the GPU after Drive sync.""")
    md("## 1 · Mount Drive and load the tested code\nThe embedded modules use the same generator and citation checks as the pilot. This section makes no model calls.")
    code('''from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
root = Path("/content/drive/MyDrive/CSC2508 - Access Control RAG/10 - Answer generation/600 pairs")''')
    modules = []
    for name in ("pilot", "validation", "generation"):
        source = Path(__file__).with_name(name + ".py").read_text(encoding="utf8")
        source = "".join(line for line in source.splitlines(True) if not line.startswith("from ."))
        if name == "pilot":
            source = source.split("def run(")[0]
        modules.append(source.rstrip())
    for module in modules:
        code(module)
    md("""## 2 · Check inputs and count model calls
The CPU export uses the approved retrieval settings, checks access and packages only permitted passages. Put `contexts.json` and `contexts.sha256` beside `answer_sample.csv` in inputs. Expect 600 pairs and 4,200 rows. Check the actual call count and changed passage orders against the reference before starting generation. Each source still gets its own output row when two sources share an answer.""")
    code(f'''spec = {spec!r}
version = "{sha(chr(10).join(modules).encode())}"
ready = False
bundle, stats = read_inputs(root, spec)
ready = True
print(stats)
print("Calls avoided:", stats["rows"] - stats["calls"])''')
    md("""## 3 · GPU setup
Use the pilot GPU class (A100, at least 22 GiB free). Switching runtimes requires rerunning sections 1 and 2. If Colab requests a restart after installation, restart, repeat sections 1 and 2, then proceed to section 4.""")
    code('''if not ready:
    raise RuntimeError("Complete the CPU preflight first")
%pip install -q transformers==4.57.3 accelerate==1.12.0
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Choose a GPU runtime")
print(torch.cuda.get_device_name(), torch.cuda.mem_get_info()[0] / 2**30, "GiB free")''')
    md("""## 4 · Generate or resume
This cell uses compute units. Greedy decoding uses the pinned Qwen revision. Each completed pair has a checksum. A failed pair restarts from its first source. Leave the runtime attached until the final manifest is written.""")
    code('''if not ready:
    raise RuntimeError("Complete preflight first")
folder, answers = execute(bundle, root / "runs", version)
print(len(answers), "rows saved in", folder)''')
    md("""## 5 · Verify saved results on CPU
Reopen in a fresh CPU runtime to verify Drive persistence. This checks checkpoints, the JSONL table and the final manifest without loading weights. Citation flags identify structural issues. Assess factual support separately.""")
    code('''from collections import Counter
if not ready:
    raise RuntimeError("Complete preflight first")
folder, rows = execute(bundle, root / "runs", version, review=True)
print(folder)
print("Rows by source", Counter(row["source"] for row in rows))
print("Validation flags", Counter(f for row in rows for f in row["validation"]["flags"]))
fresh = [r for r in rows if r["reused_from"] is None]
print(len(fresh), "calls;", len(rows)-len(fresh), "reused answers")
print("Model generation seconds excluding cached copies", sum(r["response"]["seconds"] for r in fresh))
assert len(rows) == stats["rows"] and len(fresh) == stats["calls"]''')
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    path = REPO_ROOT / "notebooks/10_answer_generation.ipynb"
    path.write_bytes(json.dumps(build(cfg), ensure_ascii=False, indent=1).encode())
