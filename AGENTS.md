# Instructions for coding agents

This file is for any AI coding agent working in this repository (Codex, Claude Code and others). Humans: this is also the short version of how we work.

**Project:** CSC 2508 course project. We measure how much answer quality a permission-aware retrieval strategy (post-filtering, in-search filtering, per-role indexes) loses compared with exact search over the same permitted passages, and which users lose most. FiQA (BEIR), `all-mpnet-base-v2` embeddings, FAISS HNSW, a small open LLM for answers and a different LLM as judge.

## 1. Start of every session

1. `git pull` on `main`, then look at open pull requests to see what the other teammate is changing.
2. Read `TIMELINE.md`: **Section 5 (Plan)** for what comes next, **Section 3 (Status tracker)**, **Section 3a (Handover notes)** and **Section 6 (Decision log)**.
3. **Do not re-decide anything in the Decision log.** If you think a logged decision is wrong, say so to your human and in the PR, but do not change course on your own.
4. Confirm which step and which track you are working on before writing code.

## 2. Hard rules

- **Never commit or push to `main`.** Work on a feature branch and open a pull request. The other teammate reviews and merges.
- **Never rerun or overwrite the shared outputs:** `src.embed`, `src.organization`, `src.reference`, `src.postfilter --stage all --force`, or anything with `--force` on outputs you did not create in this PR. All experiments use the data restored from the shared checkpoint (see `SETUP.md`).
- **Choose settings on the development split only; report on test.** Never pick a setting by looking at test results.
- **Never commit** `data/`, vectors, indexes, archives, model caches, `.venv/`, secrets, tokens, private links (including Drive links) or server login details. The repo is public.
- **Stay inside your track's files** (Section 4). If you must change a shared file, keep the change small and say why in the PR.
- **When unsure, stop and ask your human.** Record anything unresolved as an open question in the PR and in `TIMELINE.md` Section 7.

## 3. Environment and code conventions

- Environment: Python 3.13 in `.venv`, installed from `requirements-cpu.txt` (see `SETUP.md`). Saved outputs check FAISS and NumPy versions, so do not upgrade pinned packages. If you add a library, add it to the requirements and say so in the PR.
- Run everything from the repo root as modules: `python -m src.<name>`.
- Every script starts with `cfg = load_config()` and `set_seed(cfg["seed"])` from `src.config`. Seed is 42.
- **No numbers in code.** Settings go in `configs/config.yaml`, in a block named after your component (for example `per_role:`, `in_search:`, `rag:`, `judge:`). Only edit your own block.
- Load inputs only through the existing loaders: `load_embeddings(cfg)` (`src.embed`), `load_organization(cfg)` (`src.organization`), `load_reference(cfg)` (`src.reference`), and the post-filtering development artifacts in `src.postfilter`.
- Follow the post-filtering pattern for new experiments:
  - large outputs under `data/benchmarks/<strategy>/all-mpnet-base-v2/`, never in git;
  - a `meta.json` with input and output SHA-256 hashes, written last;
  - refuse to overwrite finished outputs unless `--force` is given;
  - small reports, CSVs and plots in `results/<strategy>_<split>.*`.
- Reuse the same dev and test workloads, exact references and timing samples as post-filtering, and the same timing protocol (one CPU thread, 1 warm-up, 3 repeats).
- Keep two recall measures with separate names: **exact overlap** (share of the exact permitted top 5 recovered) and **relevance recall** (share of permitted FiQA relevance labels found).
- Every strategy must be tested for zero forbidden passages. Add tests under `tests/`. Run `python -m unittest discover -s tests -v` before opening a PR; all tests must pass.

## 4. Tracks and the files they own

Until the Step 8 checkpoint (phase 4 in `TIMELINE.md` Section 5), work runs in two tracks.

| Track | Owner | Owns | Shared files it may touch |
|---|---|---|---|
| **R: Retrieval** (per-role indexes, in-search filtering, Step 7 and 8) | Atharva | `src/per_role.py`, `src/in_search.py`, `tests/test_per_role.py`, `tests/test_in_search.py`, `results/per_role_*`, `results/in_search_*`, `results/operating_points.json` | its own blocks in `configs/config.yaml`; its rows in `TIMELINE.md` |
| **G: Generation** (RAG pipeline, generator, judge, sampling, Steps 9 to 11) | Patricio | `src/rag/`, `prompts/`, `tests/test_rag*.py`, `results/answer_sample.csv`, `results/answers_*`, `results/judge_*` | its own blocks in `configs/config.yaml`; its rows in `TIMELINE.md` |

Helper code needed by both tracks goes in a separate small PR that both teammates see.

### Hand-off files between tracks

These two files are the contract between the tracks. Do not change their format without agreement in a PR.

**`results/answer_sample.csv`** (written by Track G; used by both). One row per sampled test pair:

| Column | Meaning |
|---|---|
| `sample_id` | 0, 1, 2, ... |
| `workload_id` | row in the test workload (`load_organization(cfg)["workload"]`) |
| `question_id`, `user_id` | as in the workload |
| `access_level` | `low`, `medium` or `high` |
| `question_type` | `in_department`, `cross_department` or `mixed` |

**`results/operating_points.json`** (written by Track R at the Step 8 checkpoint; used by Track G). A list with one entry per operating point:

```json
[
  {
    "name": "postfilter_c25_ef128",
    "strategy": "postfilter",
    "settings": {"candidate_count": 25, "ef_search": 128},
    "kind": "lossy",
    "test_exact_overlap": {"low": 0.812, "medium": 0.884, "high": 0.986},
    "topk_file": "data/benchmarks/postfilter/all-mpnet-base-v2/test/c25_ef128/topk.npz"
  }
]
```

- `kind` is `lossy` or `near_exact`. The reference (exact permitted search) is always included by Track G and is not listed here.
- Every `topk_file` uses the post-filtering format: arrays `passage_rows` (one row of 5 per pair, indexes into `passage_ids`, padded with -1), `scores` (padded with -inf) and `workload_ids` (aligned to the rows). New strategies save their test top 5 in the same format.
- Track R also provides a function that, given an operating point name and a `workload_id`, returns the saved top 5 passage IDs (fewer if the result was short), so Track G never re-runs retrieval. Name it and its module in the PR that creates this file.

## 5. Every pull request

- One step or one clear piece of a step per PR. Branch names: `step6-per-role`, `step9-rag-pipeline`, `docs-...`.
- Fill in the PR template completely.
- **Update `TIMELINE.md` in the same PR:**
  - change only the Status tracker rows and Handover notes for your own step;
  - add new decisions as **new rows at the bottom** of the Decision log (never edit old rows);
  - remove open questions you answered and add new ones.
- Before opening the PR, rebase on the latest `main` to avoid conflicts in `TIMELINE.md` and `configs/config.yaml`.

## 6. Reviewing the other teammate's PR

When asked to review, check: the rules in Section 2, tests pass and include a forbidden-passage check, settings were chosen on dev only, no data or secrets committed, `TIMELINE.md` updated, and the hand-off file formats unchanged. Report findings to your human as a list; do not push changes to someone else's branch.
