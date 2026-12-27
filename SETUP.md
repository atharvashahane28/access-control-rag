# Start on another computer

Use this path to continue retrieval work with the saved checkpoint. **No GPU or embedding regeneration is required.** The recorded environment used Python 3.13.6; use Python 3.13 and the pinned CPU dependencies below.

## 1. Clone and install

```bash
git clone https://github.com/atharvashahane28/access-control-rag.git
cd access-control-rag
```

Windows / PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

macOS / Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-cpu.txt
```

Install dependencies while you have internet. The ZIP contains project artifacts, not an installed Python environment. If a pinned wheel is unavailable for your platform, use a supported Python 3.13 environment rather than changing versions silently: artifact validation checks FAISS and NumPy versions.

## 2. Restore the data checkpoint

Download **`access-control-rag-checkpoint-2026-12-15.zip`** (790,340,937 bytes; approximately 790 MB) from your Professional Google Drive account, inside the folder **`access-control-rag-checkpoint-2026-12-15`**. Private Drive URLs are omitted from this repository.

**Upload verified December 15, 2026:** Drive's file size, SHA-256, and MD5 match the verified local archive. Its 202 payload files include the complete model and all saved experiment artifacts; 24 embedded manifests and 109 artifact hash links were checked. Use this dated checkpoint: the older Drive `data.zip` is from November 17 and lacks the post-filtering benchmark.

Open the checkpoint ZIP and copy **only its `data/` folder** into your fresh clone. Keep the current source, configuration, and documentation from Git. The result should be:

```text
access-control-rag/
  src/
  tests/
  configs/
  results/
  data/
    fiqa/
    embeddings/all-mpnet-base-v2/
    organization/all-mpnet-base-v2/test/
    reference/all-mpnet-base-v2/test/
    benchmarks/postfilter/all-mpnet-base-v2/
    hf-cache/
    run-logs/
```

The checkpoint includes development-query vectors, the shared HNSW index, all raw dev/test results, timing samples, the frozen selection, and the complete pinned embedding model. Avoid an extra `data/data/` nesting level.

Archive SHA-256:

```text
7f483bb724e74f056facf287906c3eef8e5b76c022ba758745f6d0785dc37b7f
```

Verify it with `Get-FileHash -Algorithm SHA256 <zip-path>` in PowerShell, `sha256sum <zip-path>` on Linux, or `shasum -a 256 <zip-path>` on macOS. The ZIP also contains restore notes, a per-file hash manifest, and a CPU dependency list.

## 3. Check that you are ready

From the repository root on Windows:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.postfilter_audit
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

Expected: **all tests pass**; the audit checks 207,558 development and 268,551 test configuration-pair outputs, reports zero unauthorized results, and confirms the original test artifacts are unchanged. Tests use small fixtures and also work without `data/`; the full audit requires the restored checkpoint.

The CPU setup intentionally validates through tests and audits. `src.hello` and new embedding generation additionally import Sentence Transformers/PyTorch; install the full embedding environment only when needed. See [the GPU environment report](results/gpu_embedding_run.md).

## 4. Resume work

**Human calibration** needs only the [offline review forms](README.md#current-task-for-both-reviewers). The coordinator uses the [notebook guide](notebooks/README.md) to score completed submissions. No checkpoint is needed for manual review.

**Next milestone: time all three strategies in one session.** Their separate experiments are done. Reuse the existing permissions, development/test workloads, exact references, and timing samples. Tune on development only; retain the frozen post-filtering configuration (`k'=500`, `efSearch=512`).

The checkpoint is already prepared and evaluated. Start with implementation/tests rather than rerunning `src.embed`, `src.organization`, `src.reference`, or `src.postfilter --stage all --force`. Those commands regenerate or replace completed outputs. Treat timing results from another machine as a new measurement session.

If you only have the clone, you can still implement methods, write fixture tests, inspect committed aggregate results, and draft the report. Full experiments and saved-output audits require `data/`.

For `Stale inputs/settings`, first check the pinned package versions, unchanged config, correct ZIP, and directory layout. For missing files, check that the complete `data/` folder was restored. Keep data, archives, caches, indexes, and `.venv` out of Git.

See [TIMELINE.md](TIMELINE.md) for status and [the test benchmark report](results/postfilter_test.md) for existing results.
