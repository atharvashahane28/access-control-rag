"""Build a CPU-first, opt-in Colab scorer for a single frozen generation notebook."""
import ast
import json
from pathlib import Path

from src.config import REPO_ROOT, load_config
from src.rag.build_notebook import build as generation_notebook
from src.rag.judge_v2 import sha


def build(cfg, gold_hash):
    step10 = generation_notebook(cfg)
    if step10 != json.loads((REPO_ROOT / "notebooks/10_answer_generation.ipynb").read_bytes()):
        raise ValueError("Step 10 notebook differs from its builder")
    header = next("".join(c["source"]) for c in step10["cells"] if c["source"][0].startswith("spec = "))
    spec, generator_version = [ast.literal_eval(stmt.value) for stmt in ast.parse(header).body[:2]]
    base, v = cfg["judge"], cfg["judge_v2"]
    phi = dict(model=v["challenger"], revision=v["revision"], seed=cfg["seed"],
               min_free_gib=v["min_free_gib"], max_new_tokens=base["max_new_tokens"],
               max_prompt_tokens=base["max_prompt_tokens"], rubric=v["rubric_version"],
               transformers=v["transformers"], accelerate=v["accelerate"])
    rubric = (REPO_ROOT / "results/judge_rubric_v2.md").read_text(encoding="utf8")
    cells = []

    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", """# Step 11.4 · Phi-4 judging for 600 pairs
**CPU checks only by default.** Keep both switches off until the human calibration has been reviewed and Step 10 is complete. This notebook reads the 600-pair run directly. It never regenerates Qwen answers.

## 1 · Verify the sample and permitted FiQA evidence
Use the Professional account. This section works before answer generation.""")
    add("code", '''from google.colab import drive
from pathlib import Path
drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/CSC2508 - Access Control RAG")
generation = project / "10 - Answer generation/600 pairs"
root = project / "11.4 - Full judging - 600 pairs"
CALIBRATION_REVIEWED = False
RUN_JUDGE = False
batch = None''')
    modules = []
    for name in ("validation", "generation", "judge_v2", "full_judge"):
        source = Path(__file__).with_name(name + ".py").read_text(encoding="utf8")
        source = "".join(line for line in source.splitlines(True) if not line.startswith("from ."))
        if name == "generation":
            source = source.replace("factory=load_generator", "factory=None")
        modules.append(source)
        add("code", source)
    version = sha(json.dumps([modules, spec, generator_version, gold_hash, rubric, phi]).encode())
    add("code", f'''spec = {spec!r}
generator_version = {generator_version!r}
phi = {phi!r}
rubric = {rubric!r}
version = {version!r}
records = evidence_for(root, generation, spec, {gold_hash!r})
print(len(records), "pairs verified. No model loaded.")''')
    add("markdown", """## 2 · Verify Step 10 and count judge calls
Run after Step 10 finishes and Drive syncs. Missing contexts or checkpoints stop here. Expect 4,200 rows. Check the distinct call count before spending compute units. Both answer orders are retained. No reference self-comparisons.""")
    add("code", '''batch = None
batch = plan(generation, spec, generator_version, records, rubric)''')
    add("markdown", """## 3 · Optional GPU scoring
Only after reviewing the 50-case calibration and approving the v2 rubric, use a fresh BF16 GPU with at least 34 GiB free. Set both switches in section 1 to True and rerun sections 1–3. Use one writer. If installation restarts Colab, repeat the checks. Resume with the same notebook and unchanged inputs.""")
    add("code", f'''if batch is not None and CALIBRATION_REVIEWED and RUN_JUDGE:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers=={v['transformers']}", "accelerate=={v['accelerate']}"], check=True)
else:
    print("GPU setup disabled")''')
    add("code", '''if batch is not None and CALIBRATION_REVIEWED and RUN_JUDGE:
    folder, scores = grade(batch, root / "runs", phi, version)
else:
    print("Scoring disabled. No model loaded.")''')
    add("markdown", """## 4 · Read-only verification
After scoring, reconnect on CPU, leave the switches off, run sections 1–2, then enable this review. Check invalid calls, order flags and coverage before analysis. The raw judgments and scores stay private.""")
    add("code", '''VERIFY_FINISHED = False
if VERIFY_FINISHED and batch is not None:
    folder, scores = grade(batch, root / "runs", phi, version, review=True)''')
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})


if __name__ == "__main__":
    cfg = load_config()
    gold = cfg["paths"]["data_dir"] / "rag/judge_test_600/gold.json"
    target = REPO_ROOT / "notebooks/11_full_judging_600.ipynb"
    target.write_bytes(json.dumps(build(cfg, sha(gold.read_bytes())), ensure_ascii=False, indent=1).encode())
