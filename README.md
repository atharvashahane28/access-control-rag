# Permission-Aware RAG

**Research question:** How much answer quality does a permission-aware retrieval strategy lose relative to exact search over the same permitted documents, and which users are affected?

Atharva Shahane and Patricio Pizana · CSC2508, University of Toronto · Faculty: Nick Koudas

## Current checkpoint

The [six operating points](results/operating_points.json) and [600-pair sample](results/answers_sampling.md) give 4,200 contexts and 1,077 distinct Qwen calls. [Calibration](results/judge_human_calibration.md) is complete. [Full judging](results/judge_full.md) uses Phi-4 rubric 2.1 with scoring disabled by default. The full judge run is saved. The [statistical analysis guide](results/answers_analysis.md) covers calibration reliability, paired abstention changes and sensitivity to the answer length cap.

**[Step 12 held-out findings](results/TEST/README.md)**. In-search ef128 preserved the reference answer on 598 of 600 pairs at 0.490 ms median retrieval latency. Exact permitted search took 2.281 ms. These are retrieval times only. See the [analysis guide](results/answers_analysis.md) for reproduction. Simulated outcomes are reserved for software checks and kept outside the published test folder.

### Evaluation policy

Report answer agreement with the exact-context answer as the primary automated quality measure. See the [refusal audit](results/TEST/README.md#reading-the-results) before interpreting exploratory correctness scores. Both answers can agree and still be wrong. The [review forms](calibration/) are retained for reproducibility. Keep individual ratings and generated test outputs private.

See the [notebook guide](notebooks/README.md), [sampling method](results/answers_sampling.md), [judge comparison](results/judge_v2_review.md) and [full generation instructions](results/answers_generation.md).

See [TIMELINE.md](TIMELINE.md) for completed milestones, key results, and the ordered next steps.

**Working from another computer? Start with [SETUP.md](SETUP.md): clone, install pinned CPU dependencies, restore the checkpoint, and validate.** A GPU is not needed to continue retrieval work.

## How the experiments work

- **Corpus:** all 57,600 cleaned FiQA passages, embedded with `all-mpnet-base-v2`.
- **Permissions:** 20 synthetic departments, 60 overlapping roles, and 100 users. A pair is eligible only when the user can access at least one relevant passage.
- **Development:** 500 questions / 23,062 eligible question-user pairs, used to select parameters.
- **Test:** all 648 questions / 29,839 eligible pairs. Retrieval quality is evaluated on every pair for each of nine configurations.
- **Timing:** 700 sampled pairs per split, one warm-up and three repetitions, one CPU thread. Reported p50/p95 summarize each pair's median request latency.
- **Reference:** exact top-5 search over each user's permitted corpus. Exact-neighbor overlap and recall of permitted FiQA relevance labels are separate metrics.

Post-filtering searches the shared HNSW index, removes forbidden candidates, and returns up to five passages without refilling. Candidate counts (5–500) are **not corpus sample sizes**. Development selected **500 candidates, efSearch=512**, frozen before test evaluation. These results measure retrieval, not generated-answer quality.

## Setup and commands

Run from the repository root. Settings live in [configs/config.yaml](configs/config.yaml).

The commands below describe the original full pipeline. For continuing from saved artifacts, follow [the new-machine setup](SETUP.md) and use `requirements-cpu.txt` instead.

```bash
python3 -m venv env
source env/bin/activate
python -m pip install -r requirements.txt
python -m src.hello
```

On the existing Windows setup, use `.\.venv\Scripts\python.exe` instead of `python`. GPU embedding requires CUDA-enabled PyTorch; the verified environment is recorded in the [GPU run report](results/gpu_embedding_run.md).

For a fresh data/embedding run, point `HF_HOME` at the project cache before embedding: `export HF_HOME="$PWD/data/hf-cache"` (bash) or `$env:HF_HOME = "$PWD\data\hf-cache"` (PowerShell).

```bash
python -m src.data
python -m src.check_data
python -m src.embed --test
python -m src.embed
python -m src.check_embeddings
python -m src.organization
python -m src.reference
```

Post-filtering preparation requires the configured pinned model snapshot in `data/hf-cache/hub/`. Restore the existing cache/artifacts on this machine, or cache that revision before preparing a new run.

```bash
python -m src.postfilter --stage prepare
python -m src.postfilter --stage dev
python -m src.postfilter --stage test
# Alternatively, run these stages in order:
python -m src.postfilter --stage all

python -m unittest discover -s tests -v
python -m src.postfilter_audit
```

Completed stages refuse replacement without `--force`; `all` can reuse a validated preparation. Preserve the shared checkpoint. Run new experiments in separate output directories. Original test embeddings, organization, and reference are never overwritten. `test` requires a valid development selection and does not choose a new winner.

## Results and artifacts

| Report | Contents |
|---|---|
| [Development benchmark](results/postfilter_dev.md) | Parameter selection, full sweep, tables, and plots |
| [Test benchmark](results/postfilter_test.md) | Frozen-selection results and full descriptive sweep |
| [Per-role test benchmark](results/per_role_test.md) | Accuracy, latency and memory of one index per role |
| [In-search test benchmark](results/in_search_test.md) | Accuracy, latency and memory of filtering inside the search |
| [Retrieval findings](results/retrieval_summary.md) | Comparison of the three strategies and the settings used for the answer experiments |
| [Shared timing run](results/timing_test.md) | Speed of every strategy and exact search, measured in one session |
| [Audit summary](results/postfilter_audit.json) | Independent checks of all saved outputs |
| [Organization](results/organization_summary.md) | Roles, users, permissions, and workload counts |
| [Permitted reference](results/permitted_reference.md) | Exact-search retrieval baseline |

Small aggregate CSVs and plots are in `results/postfilter_*`. Large generated artifacts are under ignored `data/`; the benchmark uses `data/benchmarks/postfilter/<model>/`. Datasets, vectors, raw results, indexes, model caches, `data.zip`, and local environments are **not included in Git**. Restore the shared checkpoint before reproducing experiments.
