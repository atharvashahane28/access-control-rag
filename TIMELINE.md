# CSC 2508 Project: Timeline and Steps

**Project:** Does Access Control Hurt RAG Answers? Measuring Strategy-Induced Quality Loss in Permission-Aware Vector Search
**Team:** Atharva Shahane, Patricio Pizaña
**Source of truth for the plan:** the course project proposal
**Due:** December 31, 2026. There is no day-by-day schedule: work happens when it can, in the order set out in Section 5.
**Last updated:** December 27, 2026 (600 pairs, full judging and Step 12 simulation)

---

## How to use this document

This is the shared plan for the whole project. It lists every step from start to finish, in order, and the phases that lead to the deadline.

- Check the **Plan** (Section 5) for what comes next, the **Status tracker** (Section 3) for where the project stands, the **Handover notes** (Section 3a) for anything left open, and the **Decision log** (Section 6) for choices already made. Do not re-decide things that are logged there.
- When you finish a step or make a decision, update this document in the same pull request as the code.

Ground rules:

- **No day-by-day dates.** The only fixed date is the Dec 31 deadline. Work follows the order of the phases in Section 5.
- **Every change goes through a pull request** from a feature branch into `main`.
- **Coding agents follow `AGENTS.md`** (Claude Code reads it through `CLAUDE.md`). It holds the hard rules, the files each track owns and the format of the two hand-off files.
- The development pilots used Colab A100 GPUs. The full run budget remains open.
- Specific tool or model names below are **suggestions** unless they appear in the Decision log.
- **The repo is public.** Never commit passwords, tokens, private links or server login details.

---

## 1. The project in one paragraph

Companies build RAG assistants over internal documents, and each employee may only see some of those documents. Vector databases enforce this in different ways (filter after search, filter during search, or keep a separate index per role). These methods are normally judged by recall and speed. We want to know something different: **how much worse do the final answers get** under each method, compared with a perfect search over the documents the user is allowed to see, **and which users are hurt the most?**

## 2. Things that stay fixed (from the proposal)

| Item | Choice |
|---|---|
| Dataset | FiQA from the BEIR benchmark (about 57K financial passages, with questions and relevance labels) |
| Departments | About 20, made by k-means clustering of passage embeddings |
| Access levels | Low (one department), medium (a few), high (most of the corpus) |
| Reference | Exact k-NN search over each user's permitted passages |
| Strategies | (1) Post-filtering, (2) in-search filtering, (3) per-role indexes. Stretch: HoneyBee-style partitions |
| Library | FAISS, with HNSW indexes |
| k | Top 5 passages go into the prompt |
| RAG pipeline | Fixed prompt and fixed small open LLM. Only retrieval changes |
| Answer evaluation | 600 questions, LLM judge (different model from the generator), about 50 judgments checked by hand |

## 3. Status tracker

Status values: Not started / In progress / Done / Skipped.

| Step | Name | Status | Notes |
|---|---|---|---|
| 0 | Project setup | Done | Nov 15, 2026. New machines follow `SETUP.md` (Python 3.13, `.venv`, `requirements-cpu.txt`). |
| 1 | Get and check the data | Done | Nov 15, 2026. `results/data_stats.md`, `results/data_samples.md`. |
| 2 | Create embeddings | Done | Nov 15–16, 2026. `all-mpnet-base-v2`. The project uses the RTX 2070 vector set (see Decision log). |
| 3 | Build the synthetic organization | Done | Nov 16, 2026. `src/organization.py`, `results/organization_summary.md`. |
| 4 | Assign questions to users | Done | Nov 16, 2026. Test workload in `src/organization.py`; development workload added Nov 29 in `src/postfilter.py`. |
| 5 | Build the exact reference | Done | Nov 16, 2026 (test); Nov 29 (development). `src/reference.py`, `results/permitted_reference.md`. |
| 6 | Implement the three strategies | Done | Post-filtering done Nov 29 (`src/postfilter*.py`, `tests/test_postfilter.py`). Per-role indexes done Dec 22 (`src/per_role.py`, `tests/test_per_role.py`). In-search filtering done Dec 23 (`src/in_search.py`, `tests/test_in_search.py`). |
| 7 | Run retrieval experiments | Done | Dec 27, 2026. Done for post-filtering (`results/postfilter_dev.md`, `results/postfilter_test.md`), per-role indexes (`results/per_role_dev.md`, `results/per_role_test.md`) and in-search filtering (`results/in_search_dev.md`, `results/in_search_test.md`). All strategies timed together in `results/timing_test.md` (`src/timing.py`, `tests/test_timing.py`). |
| 8 | Checkpoint: review retrieval results | Done | Dec 24, 2026. Findings in `results/retrieval_summary.md`; operating points in `results/operating_points.json` (`src/operating_points.py`, `tests/test_operating_points.py`). |
| 9 | Build the RAG pipeline | Done | Qwen pilot on A100. Seven development references and two controls reviewed. All nine saved records verified. |
| 10 | Generate answers | Done | Verified 600 pairs, 4,200 contexts and 1,077 distinct generation calls. |
| 11 | Judge the answers | Done | [Calibration findings](results/judge_human_calibration.md) recorded. [Step 11.4](results/judge_full.md) freezes Phi-4 rubric 2.1. All 4,107 tasks completed. Six invalid grounding tasks require explicit missingness reporting. |
| 12 | Run the analyses | Done | [Held-out findings and paired comparisons](results/TEST/README.md). Matched shared CPU timings to six settings and checked answer order and truncation sensitivity. [Section 6 and refusal audit](results/TEST/section6/README.md). |
| 13 | Stretch goals | Skipped (planned) | Only if time remains before the deadline. |
| 14 | Write the report and presentation | Not started | |
| 15 | Final checks and submission | Not started | |

## 3a. Handover notes

- Track G completed the [Section 6 CPU audit](results/TEST/section6/README.md). Keep the original scores frozen and use the corrected copy for exploratory correctness.

**Generation handoff**

- Both [independent reviews](results/judge_human_calibration.md) are complete. Use the original private exports to run `notebooks/11_calibration_50.ipynb` with Phi-4 and the [v2 rubric](results/judge_rubric_v2.md).
- The [600-pair sample](results/answer_sample.csv) is fixed. [Full generation](results/answers_generation.md) has passed a simulated 4,200-row run. It still needs the Step 8 handoff and six saved settings. Test answers still need verification.
- See the [notebook guide](notebooks/README.md) for reproduction and [judge comparison](results/judge_v2_review.md) for limitations.

**Left open:**

- **Restore the shared checkpoint before running anything.** Follow `SETUP.md`: download `access-control-rag-checkpoint-2026-12-15.zip` from the team Drive (link shared privately), check its SHA-256, copy only its `data/` folder into the clone, install `requirements-cpu.txt` in a Python 3.13 `.venv`, then run the tests (all should pass) and `python -m src.postfilter_audit`. Saved files check the FAISS and NumPy versions, so use the pinned environment.
- **Do not rerun** `src.embed`, `src.organization`, `src.reference` or `src.postfilter --stage all --force`. They regenerate or replace the shared outputs.
- **Memory** is measured for all three strategies; see the facts below. Post-filtering and in-search filtering use the same shared index.
- **Compare latencies only with `results/timing_test.md`.** The separate reports of each strategy, and the p50 columns in the facts tables below, come from different machines and sessions.
- **Costs for Step 12:** `results/retrieval_costs.csv` has speed and memory for exact search and the six operating points, in the format `src.rag.analysis --costs` reads. `python -m src.timing --session cslab --report` rewrites it; the session's raw timings are local (`data/benchmarks/timing/`).
- **Per-role and in-search outputs are local** (`data/benchmarks/per_role/`, about 4 GB, and `data/benchmarks/in_search/`) and are not in the Dec 15 checkpoint. Recreate them with `python -m src.per_role --stage <stage>` (`build`, `dev`, `test`, `memory`, `report`), then `python -m src.in_search --stage <stage>` (`dev`, `test`, `report`).
- **Using the operating points:** `permitted_passages(name, workload_id)` in `src.operating_points` returns the saved top 5 passage IDs. It needs the saved test results of all three strategies under `data/benchmarks/`; the in-search and per-role ones are not in the Dec 15 checkpoint. To change a setting, edit `operating_points:` in `configs/config.yaml` and run `python -m src.operating_points`.
- **Python version:** the pinned environment uses Python 3.13.6. Older notes for the WSL `env` and the CSLab clone are out of date for retrieval work.
- **Requirements files:** there are three (`requirements.txt`, `requirements-wsl.txt`, `requirements-cpu.txt`). Tidy in Step 15.
- **GPU model for the CSLab run is unknown.** The report can say "a GPU node of the UofT CSLab cluster".

**Retrieval artifacts**

- Loaders: `load_embeddings(cfg)` (`src.embed`), `load_organization(cfg)` (`src.organization`), `load_reference(cfg)` (`src.reference`). Post-filtering outputs, the shared HNSW index, development vectors, development reference and timing samples are under `data/benchmarks/postfilter/all-mpnet-base-v2/`.
- New strategies should reuse the post-filtering setup: the same dev and test workloads, references and timing samples, settings chosen on dev only and reported on test.

**Data facts (after cleaning):**

| Item | Value |
|---|---|
| Passages | 57,600 |
| Test questions / relevance labels | 648 / 1,705 |
| Development questions | 500 |
| Relevant passages per test question | mean 2.63, median 2, min 1, max 15 |
| Test questions with exactly one relevant passage | 220 (34%) |
| Passage length in words | mean 133, median 91, 95th percentile 368, max 2,973 |

**Embedding facts:**

| Item | Value |
|---|---|
| Model | `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130` (pinned in the config) |
| Vectors | 768 dimensions, normalized (inner product equals cosine similarity) |
| Passages cut off at 384 tokens | 9.3% |
| Unrestricted baseline (test) | hit@5 72.2%, hit@10 78.2%, Recall@5 0.492, Recall@10 0.581, nDCG@10 0.500 |

**Organization facts:**

| Item | Value |
|---|---|
| Departments | 20; smallest 1,533 passages (2.7%), largest 5,204 (9.0%) |
| Roles / users | 60 roles; 100 users (20 low, 40 medium, 40 high; 40 hold two roles) |
| Test pairs | 29,839 (all 648 questions) |
| Development pairs | 23,062 (all 500 questions) |

| Test pairs | In-department | Cross-department | Mixed | Mean share of corpus |
|---|---:|---:|---:|---:|
| Low | 909 | 0 | 0 | 5.0% |
| Medium | 1,588 | 5,466 | 230 | 21.6% |
| High | 984 | 19,828 | 834 | 82.9% |

**Exact reference (test):** relevant passage in the top 5 for 73.3% (low), 72.4% (medium) and 71.6% (high) of pairs. Zero forbidden results.

**Post-filtering facts (test set; HNSW M=32, efConstruction=200, one CPU thread):**

| Setting (k′, efSearch) | Overlap low / med / high | Short results low / med / high | Empty results, low | p50 latency |
|---|---|---|---:|---:|
| 5, 32 | 0.540 / 0.625 / 0.888 | 71.8% / 64.1% / 23.8% | 18.0% | 0.4 ms |
| 25, 128 | 0.812 / 0.884 / 0.986 | 27.8% / 18.2% / 2.4% | 7.6% | 1.1 ms |
| 100, 128 | 0.928 / 0.973 / 0.999 | 11.6% / 4.9% / 0.1% | 2.6% | 0.6 ms (see note) |
| 500, 512 (dev-selected) | 0.984 / 0.998 / 1.000 | 2.4% / 0.4% / 0.0% | 0.6% | 3.8 ms |

- Losses fall mostly on low-access users, as the proposal expected.
- Distance computations depend only on efSearch, so raising k′ up to efSearch adds no search work.
- Exact search over the permitted passages (p50) takes 1.0 ms for low, 4.9 ms for medium and 20.0 ms for high users, so it is faster than HNSW post-filtering for low-access users.
- These settings already span low to high overlap, so Step 8 can pick post-filtering operating points from saved results.

**Per-role facts (test set; HNSW M=32, efConstruction=200, one CPU thread):**

| Setting (efSearch) | Overlap low / med / high | p50 latency |
|---|---|---:|
| 8 | 0.926 / 0.922 / 0.921 | 0.09 ms |
| 32 (dev-selected) | 0.995 / 0.991 / 0.990 | 0.20 ms |
| 128 | 1.000 / 0.999 / 1.000 | 0.60 ms |
| 512 | 1.000 / 1.000 / 1.000 | 1.72 ms |

- Overlap is almost the same at every access level, unlike post-filtering. There were no short or empty results.
- The cost is memory: 1,208,234 stored passages and 3,862.6 MiB of RAM, 21 times the shared index (183.9 MiB).

**In-search facts (test set; shared index, one CPU thread):**

| Setting (efSearch) | Overlap low / med / high | Short results low / med / high | p50 latency |
|---|---|---|---:|
| 32 | 0.935 / 0.965 / 0.989 | 0.4% / 0.0% / 0.0% | 0.19 ms |
| 128 (dev-selected) | 0.985 / 0.995 / 1.000 | 0.3% / 0.0% / 0.0% | 0.99 ms |
| 512 | 0.998 / 1.000 / 1.000 | 0.0% / 0.0% / 0.0% | 2.16 ms |

- **FAISS behaviour (1.16.0, checked in its source and by a test):** a filtered HNSW search walks through forbidden passages to reach others but never returns them. The filter does not change how far it searches, so distance computations equal those of an unfiltered search.
- At the same efSearch it beats post-filtering, because it can keep any permitted passage it meets, not only those in the final candidate list. Low-access users still lose most.
- Memory: the shared index (183.9 MiB of RAM) plus a filter of 7,200 bytes per user.

**Shared timing facts (test set; 700 pairs, 5 rounds, one thread of an AMD EPYC 7453, reserved machine):**

| Method | p50 low / med / high | RAM to serve all users |
|---|---|---:|
| Exact search, one prebuilt index per user | 0.32 / 1.90 / 7.23 ms | 7,225 MiB (calculated) |
| Post-filtering 5, 32 | 0.17 / 0.19 / 0.19 ms | 185 MiB |
| Post-filtering 500, 512 | 1.66 / 1.67 / 1.65 ms | 185 MiB |
| In-search 32 | 0.15 / 0.16 / 0.16 ms | 185 MiB |
| In-search 128 | 0.49 / 0.50 / 0.48 ms | 185 MiB |
| Per-role 8 | 0.05 / 0.10 / 0.10 ms | 3,863 MiB |
| Per-role 32 | 0.08 / 0.20 / 0.21 ms | 3,863 MiB |

- At the near-exact settings, in-search filtering is about 3.4 times faster than post-filtering with the same memory. Per-role indexes are fastest but use 21 times the memory.
- Exact search is faster than both near-exact shared-index strategies for low-access users and slowest for high-access users.
- Post-filtering and in-search memory includes one permission bit per passage and user. Exact search memory counts each user's permitted vectors separately, as they were timed.

**Notes for later steps:**

- **Step 7:** keep two recall measures with separate names: overlap with the exact permitted top 5, and recall of permitted relevance labels. Report per cell; pairs share users and questions, so they are not independent.
- **Step 10:** Reproduce the fixed sample with `python -m src.rag.sample`. The method and limitations are in [sampling notes](results/answers_sampling.md).
- **Step 11:** passages are forum answers, mostly advice and opinion; some are very short, some refer to other answers, and some "questions" are only titles.
- **Step 14 (method):** the proposal says in-search filtering "skips forbidden vectors during traversal". Describe what FAISS really does (see the in-search facts).
- **Step 14 (limitations):** synthetic permissions; one dataset, embedding model and generator; 9.3% of passages cut off; the embedding model was trained partly on Stack Exchange data, the same kind of source as FiQA (verify before stating); timing is warm, sequential and machine-specific.

---

## 4. The steps in order

Steps 0 to 8 are the **retrieval half**. Steps 9 to 12 are the **answer half**. Steps 0 to 5 are done; their outcomes are recorded in Sections 3a and 6.

### Steps 0 to 5 (done)

- **Step 0, setup:** shared repo, one config file, seed 42.
- **Step 1, data:** FiQA from BEIR, cleaned, statistics recorded.
- **Step 2, embeddings:** `all-mpnet-base-v2`, normalized, baseline nDCG@10 of 0.500.
- **Step 3, organization:** 20 k-means departments, 60 roles, 100 users.
- **Step 4, question pairs:** every pair has at least one permitted relevant passage; labelled in-department, cross-department or mixed; test and development workloads.
- **Step 5, exact reference:** exact permitted top 5 for every test and development pair.

---

### Step 6: Implement the three strategies (in progress)

**What it involves:** The three access-control methods behind one interface: given a user and a question vector, return up to 5 permitted passage IDs.

**What to do:**
- **Strategy 1, post-filtering:** done.
- **Strategy 3, per-role indexes:** one HNSW index per role, containing only that role's passages. For users with several roles, search each role index, merge, remove duplicates, keep the top 5.
- **Strategy 2, in-search filtering:** the shared HNSW index, with the user's permission mask passed into the search through a FAISS ID selector. Check the FAISS behaviour first (Section 3a). `efSearch` is the main setting.
- **Measurement hooks:** time per query, distance computations, results returned, and index memory (RAM, not only file size).
- **Correctness tests:** no strategy ever returns a forbidden passage; with very generous settings each matches the reference almost exactly.

**Ideal result:** Three tested strategies with the same inputs and outputs, zero permission leaks, and working measurements.

---

### Step 7: Run retrieval experiments (done)

**What it involves:** Every strategy on every pair across a range of settings.

**What to do:**
- Reuse the post-filtering protocol: the same dev and test workloads, the same timing sample (700 pairs per split, 1 warm-up, 3 repeats, one thread), settings chosen on dev and reported on test.
- For each strategy, setting and pair, record overlap with the exact top 5, recall of permitted labels, results returned, whether a relevant passage was returned, latency and distance computations.
- Record index memory once per strategy.
- Summarize by strategy, setting, access level and question type.

**Ideal result:** Results tables and plots for all three strategies, in the same format as `results/postfilter_*`.

---

### Step 8: Checkpoint, review retrieval results

**What to do:**
- Answer from the Step 7 results: do strategies differ from the reference, and where? Is loss concentrated in low-access users or cross-department questions? How often are results short or empty?
- Pick **2 operating points per strategy**: one lossy and one near-exact. Log them.
- Decide whether anything from Step 13 is worth attempting, given the time left.

**Ideal result:** A short written summary of retrieval findings (first draft of the report's retrieval section) and the logged operating points.

---

### Step 9: Build the RAG pipeline

**What it involves:** Turning retrieved passages into an answer. *Does not depend on Steps 6 to 8.*

**What to do:**
- **Decide hardware first** (CSLab GPU nodes or an RTX 2070, 8 GB) and log it.
- Pick the **generator**, a small open LLM that fits that hardware, and log it.
- Write one fixed prompt template (instructions, passages, question), at temperature 0.
- Decide and log what happens with fewer than 5 passages or none: the prompt simply holds fewer passages, and the model answers only from what it is given.
- Test on 5 to 10 questions with reference context and read the answers.

**Ideal result:** A function from (question, passages) to answer, with sensible, repeatable output.

---

### Step 10: Generate answers

**What to do:**
- Use 600 test pairs, **stratified** by access level and question type, with a written rule for mixed pairs and repeated questions. Fix the sample with the seed and save it (this can be done before Step 8).
- Generate answers from (a) the reference context and (b) each strategy at each operating point.
- **Cache:** if a strategy returns exactly the reference's 5 passages in the same order, reuse the reference answer.
- Save every answer with the exact passages used.

**Ideal result:** A saved table with one row per sampled pair and context source.

---

### Step 11: Judge the answers

**What to do:**
- Pick the **judge model** (different from the generator) and its hardware; log both.
- Write a rubric for **correctness** (does the answer cover the key points of the labelled relevant passage?) and **agreement with reference** (does it say the same as the reference-context answer?).
- Run the judge on all answers.
- **Hand check:** about 50 judgments, labelled independently by both teammates; report agreement and fix the rubric if it is below about 80%.

**Ideal result:** Both scores for every answer and a trustworthy agreement rate.

---

### Step 12: Run the analyses

- **Analysis 1, answer quality versus recall:** per strategy and operating point.
- **Analysis 2, who loses:** answer loss by access level and question type, and for short or empty results.
- **Analysis 3, cost at equal quality:** memory and latency each strategy needs for the same answer quality. Include exact search over permitted passages, which is the fastest option for low-access users.
- Use **paired comparisons** and bootstrap confidence intervals. Do not over-claim.

---

### Step 13: Stretch goals (only if time remains)

- **HoneyBee-style partitions** as a fourth strategy.
- **Answer-aware tuning:** cost of hitting a 0.95 recall target versus an answer-quality target. The post-filtering selection rule (0.95 overlap at every level) is already a first half of this.

---

### Step 14: Write the report and presentation

- Reuse the proposal for introduction, background and methodology, updating anything that changed (see the Decision log).
- Add the setup with exact settings, retrieval results, answer results, the three analyses, limitations and future work.
- Write it as a 10-page paper in ACM Conference Proceedings format (mandatory). Connect the findings to the course concepts and the cited related work.
- Prepare slides only if the course confirms they are required (the course page does not mention them).

**Ideal result:** A complete draft both teammates have edited, with every number traceable to a saved results file.

---

### Step 15: Final checks and submission

- Re-run the analysis scripts from a clean checkout plus the checkpoint and confirm the numbers match the report.
- Check every claim in the report against the result tables.
- Tidy the README and requirements files.
- Submit.

---

## 5. Plan to the deadline

**Due December 31, 2026.** There are no day-by-day dates. Work happens when it can, in the order of the phases below; each phase ends at a clean stopping point. In phases 1 to 3 the two tracks run in parallel; from phase 4 both teammates work together.

**Track R (Retrieval):** complete shared timing and provide the six saved retrieval outputs from Step 8. **Owner: Atharva.**

**Track G (Generation):** coordinate human calibration, then run generation and judging after Step 8. **Owner: Patricio.**

| Phase | Track R (Retrieval) | Track G (Generation) | Done when |
|---|---|---|---|
| **1. Set up** | Restore the checkpoint (Section 3a). Start **per-role indexes** | Choose **hardware** and **generator**. Write the fixed prompt, including the rule for short and empty results | Both teammates on the same data; decisions logged |
| **2. Build** | Per-role indexes built and tested. Then **in-search filtering**: check FAISS behaviour, implement, test | Pipeline answers 5 to 10 questions from reference context; read by eye. Choose the **judge** and write the rubric. Draw and save the **600-pair sample** | All three strategies implemented; pipeline and judge working |
| **3. Measure** | Step 7 sweeps for per-role and in-search on dev and test; measure memory | Trial run: generate and judge about 20 pairs; estimate the full run time | Retrieval results for all strategies; run-time estimate |
| **4. Checkpoint (together, hard stop)** | **Step 8:** pick 2 operating points per strategy; write `results/operating_points.json` | Start **generation** (can run unattended) | Operating points logged; generation running |
| **5. Answers** | Start the **report**: introduction, background, method, retrieval results | Generation finishes; run **judging**. Both teammates hand-label the same 50 judgments independently; measure agreement and fix the rubric if below ~80% | Every answer judged |
| **6. Analyse and write (together)** | **Step 12 analyses**, then the **full report draft** (and slides, if required); both teammates edit | | Draft complete |
| **7. Finish (together)** | **Step 15:** re-run the analysis scripts from a clean checkout, check every number, submit by Dec 31 | | Submitted |

**Gates and rules:**
- **Phase 4 gates test generation.** The current exporter requires all six operating points. Development pilots and human calibration can proceed independently.
- **Size the LLM run in phase 3** from the trial. If generation plus judging would take more than about a day, cut scope then, not later.
- **Leave real time for writing.** Start the report as soon as the retrieval side reaches phase 5; do not leave all of it to the final days before Dec 31.

**If behind, cut in this order:**
1. Step 13.
2. 1 lossy operating point per strategy, plus the reference.
3. If compute is exhausted, agree on a smaller scope before generation and retain the archived 300-pair baseline.
4. Hand check by one person instead of two.
5. Keep in-search filtering (it is in the proposal). If FAISS behaviour stays unclear, implement it with the ID selector and state exactly what it does.

## 6. Decision log

Record every choice here so it is not re-decided.

| Date | Decision | Reason |
|---|---|---|
| Nov 15, 2026 | One shared plan; random seed 42 in `configs/config.yaml`, applied through `set_seed()`. | One fixed seed everywhere. |
| Nov 15, 2026 | All settings in `configs/config.yaml`; code in `src/`, run from the repo root as modules. | No hidden numbers; one way to run things. |
| Nov 15, 2026 | FiQA downloaded as the official BEIR zip and checked against BEIR's MD5. IDs are strings; columns `passage_id`, `question_id`, `text`. | No extra dependencies; no ID mismatches. |
| Nov 15, 2026 | The 38 empty passages and the 1 label pointing to one are removed inside `src/data.py`. | They cannot be embedded or answer anything; no question is lost. |
| Nov 15, 2026 | Small result files are committed; data, vectors, indexes and archives stay out of git. | Real numbers in the repo; the repo stays small. |
| Nov 15, 2026 | The repo is public. | Never commit anything private. |
| Nov 15, 2026 | Embedding model `sentence-transformers/all-mpnet-base-v2` (768 dimensions, 384 tokens), replacing the suggested `all-MiniLM-L6-v2`. | A stronger model leaves more answer quality for a strategy to lose. Costs: indexes twice as large, 9.3% of passages cut off. |
| Nov 15, 2026 | Vectors are normalized float32 in `data/embeddings/<model>/`, loaded only through `load_embeddings(cfg)`. | Cosine via inner product; IDs and rows stay in step. |
| Nov 15, 2026 | One set of vector files for the whole project; nobody re-embeds separately. | Every result must rest on the same vectors. |
| Nov 15, 2026 | Step 2 baseline accepted (nDCG@10 of 0.500, `results/embedding_baseline.md`). | Matches the published figure. |
| Nov 16, 2026 | Departments: k-means (Lloyd), 20 clusters, `n_init` 10, `max_iter` 300, `tol` 1e-4, seed 42, 4 threads. | Reproducible from the seed. |
| Nov 16, 2026 | Roles: one low, medium and high role per home department, covering 1, 4 and 16 departments; extra departments picked at random (seeded). | Random choice keeps cross-department questions from being artificially easy. |
| Nov 16, 2026 | Users: per home department 1 low, 2 medium, 2 high (100 total); the second medium and high user also holds one outside department's low role. Permissions are the union of roles. | Gives 40 multi-role users for per-role indexes. Experimental choices, not a model of a real company. |
| Nov 16, 2026 | Question labels use only permitted relevant passages: in-department, cross-department, or **mixed** (both). | No pair is forced into the wrong group. |
| Nov 16, 2026 | All eligible pairs are kept, not sampled; results are reported per cell. | Every cell has more than 50 pairs; sampling is left to Step 10. |
| Nov 16, 2026 | Exact reference: FAISS `IndexFlatIP` per user on CPU, k = 5. Outputs are protected from overwriting and hash-checked. | Every strategy is compared with a reference built from the same inputs. |
| Nov 29, 2026 | **Development/test split:** FiQA's 500 dev questions with the same 100 users (23,062 pairs) are used only to choose settings; the 648 test questions are used only to report results. Settings are frozen before test evaluation. | Choosing settings on test results would flatter the numbers. Adopted by the team Dec 16. |
| Nov 29, 2026 | Shared HNSW index: M = 32, efConstruction = 200, seeded, single-threaded build. Post-filtering grid: k′ ∈ {5, 25, 100, 500} with efSearch ∈ {32, 128, 512}, keeping k′ ≤ efSearch (9 settings). | Includes cheap settings so recall varies. |
| Nov 29, 2026 | Timing protocol: one CPU thread, 700 sampled pairs per split (up to 100 per access-level and question-type cell), 1 warm-up and 3 repeats, p50 and p95 of per-pair medians. Exact search over permitted passages is timed on the same pairs. | Same pairs and schedule for every method. |
| Nov 29, 2026 | Post-filtering dev selection rule: fastest setting with at least 0.95 overlap at every access level. Result: k′ = 500, efSearch = 512. | A near-exact reference setting. Step 8 operating points are chosen separately. |
| Dec 15, 2026 | The shared data is the checkpoint `access-control-rag-checkpoint-2026-12-15.zip` (link shared privately), restored as described in `SETUP.md`, with `requirements-cpu.txt` on Python 3.13. | Both teammates work from identical, hash-checked files. |
| Dec 16, 2026 | **The project uses the RTX 2070 vector set** (in the Dec 15 checkpoint). The CSLab set is retired. | All Steps 3 to 7 outputs are built on it. |
| Dec 16, 2026 | **Dated schedule:** due Dec 31, internal target Dec 27, Dec 28 to 31 buffer (Section 5). Replaces the earlier "no calendar schedule" rule. | The deadline is now known. |
| Dec 16, 2026 | Work runs in two parallel tracks, Retrieval (R) and Generation (G), until the Dec 21 checkpoint. | Step 9 does not depend on Steps 6 to 8. |
| Dec 16, 2026 | **2 operating points per strategy** (one lossy, one near-exact) go into the answer experiments. Step 13 is skipped unless the buffer days are free. | Keeps the LLM run small enough for the schedule. |
| Dec 16, 2026 | **All changes go through pull requests** from feature branches into `main`, with branch protection on `main` and the PR template in `.github/`. | Both teammates see each change before it lands. |
| Dec 16, 2026 | **Agents coordinate through the repo.** `AGENTS.md` is the shared rule file for every coding agent; `TIMELINE.md` is the shared state, updated in every PR (own Status rows, new Decision log rows at the bottom). | The agents cannot talk to each other directly, so the repo is the one place both read and write. |
| Dec 16, 2026 | **Hand-off files between tracks:** `results/answer_sample.csv` (the 300-pair sample) and `results/operating_points.json` (the Step 8 operating points), in the formats defined in `AGENTS.md`. Each track owns its own files and its own `configs/config.yaml` blocks. | Fixes the contract between the tracks before either side writes code, so the two agents do not clash. |
| Dec 21, 2026 | **Track owners:** Atharva owns Track R (Retrieval); Patricio owns Track G (Generation). From Dec 22 both work on the remaining steps together. | Agreed by both teammates. |
| Dec 21, 2026 | **No dated schedule.** The day-by-day schedule and the Dec 27 internal target (Dec 16 rows above) are replaced by an ordered plan of phases (Section 5). The only fixed date is the Dec 31 deadline. Two operating points per strategy and the cut order still stand; Step 13 is attempted only if time remains. | Both teammates work when they can, so fixed days would not be followed. |
| Dec 21, 2026 | **Report format:** 10-page research paper in the standard ACM Conference Proceedings format. | Required by the course page, which says the format and page limit are mandatory. |
| Dec 21, 2026 | **Per-role indexes:** same build settings as the shared index (M = 32, efConstruction = 200, seeded, one thread); efSearch ∈ {32, 128, 512}; top 5 taken from each of the user's role indexes, then merged and de-duplicated. The dev selection rule is the post-filtering one. | Same settings and rule keep the strategies comparable. |
| Dec 22, 2026 | **Per-role efSearch grid extended to {8, 32, 128, 512}** (adds 8 to the Dec 21 row above). Decided on development results, before any per-role test run. | On dev, efSearch 32 already reaches about 0.99 overlap at every access level, so the old grid had no lossy setting for Step 8. efSearch 8 gives about 0.92. |
| Dec 23, 2026 | **In-search filtering:** the shared index searched with a FAISS ID selector (one bit per passage); efSearch ∈ {32, 128, 512}; same dev selection rule as the other strategies. | Reuses the post-filtering index, so the two strategies differ only in how they filter. |
| Dec 22, 2026 | Step 9 uses only returned passages in rank order, dropping padding without refilling. Empty contexts use the same prompt with an empty passage map and require an abstention. | Prevents padding from indexing the final passage and keeps the prompt consistent. |
| Dec 23, 2026 | Step 9 pilot uses Colab and Qwen2.5-7B-Instruct at the revision in the rag config, FP16 and greedy decoding. | Use available compute units and check grounding and abstention before selecting the final generator. |
| Dec 23, 2026 | Seed 42, 100 distinct questions per access level, no question repeated across levels. Keep mixed separate. Sample questions before users, starting with the smallest question pools. | Balance access groups and prevent questions eligible for many users from dominating. Use the same 300 pairs for every operating point. |
| Dec 23, 2026 | Step 10 caches identical ordered passage IDs and prompts within a single sample pair. Keep a separate row per source with provenance and checkpoint each pair. | Avoid duplicate inference, preserve matched comparisons and allow Colab restarts. |
| Dec 23, 2026 | Step 11 pilot uses Mistral NeMo Instruct 2407 on a fresh A100 in BF16. See `notebooks/11_judge_pilot.ipynb`. | Separate model family. Score correctness and grounding on nine development answers. Check both orders of two non-self agreement comparisons. |
| Dec 23, 2026 | Step 11 v2 compares Mistral NeMo and Phi-4 sequentially in BF16 on the same 79 requests per judge. | Separate gold sufficiency, explicit refusal rules and synthetic controls isolate the first pilot's failure modes. No winner selected before calibration. |
| Dec 23, 2026 | Select Phi-4 with v2 rules. Use 50 fresh development cases and two independent forms in `notebooks/11_human_calibration.ipynb`. | Check short and empty post-filtering contexts before evaluating the test set. Track human agreement and raw and adjusted judge scores separately. |
| Dec 23, 2026 | Reduce calibration to 50 decisions per reviewer. Use `notebooks/11_calibration_50.ipynb`. | Split distinct cases evenly between correctness and agreement, balancing the seven strata. No separate human grounding or sufficiency estimates. |
| Dec 27, 2026 | Expand Step 10 to 600 pairs before generation. Preserve the original 300 as IDs 0–299 and append 300 unseen questions. | Few in-search results differed from the reference. Extra pairs improve coverage without selecting individual cases by outcome. |
| Dec 27, 2026 | Step 11.4 preserves raw and adjusted Phi-4 scores, order checks and resumable checkpoints. Step 12 compares strategies with the exact reference within pairs and resamples users within access levels. | Keep simulated outcomes separate from test results. Agree on the cost comparison margin before examining test scores. |
| Dec 24, 2026 | **Step 8 operating points** (lossy, near-exact): post-filtering `c5_ef32`, `c500_ef512`; in-search `ef32`, `ef128`; per-role `ef8`, `ef32`. Lossy is the cheapest setting tried; near-exact is the dev-selected setting. | One simple rule for all strategies that does not use test results. |
| Dec 27, 2026 | **Shared timing run:** all 16 settings plus exact search, timed in one session on a reserved CSLab CPU machine; 5 rounds in random order, one thread, same 700 pairs, warm-up and repeats as before. Report the median round. | Same machine and moment for every strategy; rounds show how much timings vary. |
| Dec 30, 2026 | Record the pre-test freeze of Phi-4 rubric 2.1. Revise correctness only and retain the other 2.0 judgments. | On 25 development cases raw correctness matches rose from 11 to 14 and 12 to 13 against the two independent reviewers. See [calibration](results/judge_human_calibration.md). |
| Dec 30, 2026 | Use primary-order agreement with exact permitted search as the main endpoint. Correctness stays exploratory. | Agreement matched the reviewers on 20 and 19 of 25 cases. Correctness missed the 80% threshold. The post-test CPU correction zeros 213 positive bare-refusal scores without changing agreement or raw results. |

## 7. Open questions

| Question | Needed by |
|---|---|
| Where and exactly when is the report submitted, do references count toward the 10 pages, and are slides or a presentation required? (Not on the course page; check Quercus or ask the instructor.) | Phase 5 |
| Post-filtering was timed on a different machine from the one Track R will use. Do we re-time it on the Track R machine, in a new folder, so latencies are comparable? | Phase 3 |
| Which GPU and runtime budget will the full generation and judging runs require after the Colab pilot? | Phase 1 |
