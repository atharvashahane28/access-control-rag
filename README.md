# Access Control in RAG: What Happens to the Answers?

Companies increasingly use retrieval-augmented generation (RAG) to answer questions from their internal documents. Because employees have different permissions, the search step may only return passages that the person asking is allowed to read. Vector databases can enforce this in several ways, and the cheaper ones sometimes miss passages that the user was entitled to see.

This project measures how often that changes the final answer, and which users are affected. We compare three access-control strategies with an exact search over the same permitted passages, first on the passages they retrieve and then on the answers a language model writes from them.

**Authors:** Atharva Shahane and Patricio Pizaña<br>
**Course:** CSC2508 Advanced Data Systems, University of Toronto (Prof. Nick Koudas), Fall 2026

## The three strategies

| Strategy | How it works | Main drawback |
|---|---|---|
| **Post-filtering** | Searches one shared index, then discards the passages the user may not see | Can return too few passages, or none |
| **In-search filtering** | Searches the same index, but only permitted passages can enter the result | Can still miss passages when the search is kept short |
| **Per-role indexes** | Keeps a separate index for each role and merges the results | Stores the same passage many times |

All three use HNSW graph indexes in [FAISS](https://github.com/facebookresearch/faiss).

## Results

Each strategy was tested at a cheap setting and at a near-exact one. *Overlap* is the share of the exact top five passages that the strategy also found, measured on 29,839 question-user pairs. *Answers preserved* counts how many of 600 answers kept the same meaning as the answer based on exact search, as judged by a second language model.

| Strategy | Setting | Overlap, low-access users | Overlap, high-access users | Answers preserved | Median search time | Memory |
|---|---|---:|---:|---:|---:|---:|
| Post-filtering | cheap | 0.540 | 0.888 | 519 / 600 | 0.18 ms | 185 MiB |
| In-search filtering | cheap | 0.935 | 0.989 | 587 / 600 | 0.16 ms | 185 MiB |
| Per-role indexes | cheap | 0.926 | 0.921 | 543 / 600 | 0.08 ms | 3,863 MiB |
| Post-filtering | near-exact | 0.984 | 1.000 | 600 / 600 | 1.66 ms | 185 MiB |
| In-search filtering | near-exact | 0.985 | 1.000 | 598 / 600 | 0.49 ms | 185 MiB |
| Per-role indexes | near-exact | 0.995 | 0.990 | 593 / 600 | 0.18 ms | 3,863 MiB |
| Exact search | reference | 1.000 | 1.000 | reference | 2.28 ms | 7,225 MiB |

- **Cheap post-filtering is hardest on users with less access.** It preserves 82% of answers for low-access users and 94% for high-access users.
- **In-search filtering avoids most of that loss.** At the cheap setting it does the same amount of search work as post-filtering, yet 13 answers change instead of 81.
- **Per-role indexes are fast and treat users almost equally,** but they need about 21 times the memory of a single shared index.
- **Exact search is sometimes the better choice.** For users who may read up to about 6% of the corpus, it is faster than near-exact in-search filtering and misses nothing.
- **Which passages are lost matters.** When the retrieved passages changed, 69% of answers still kept their meaning. That fell to 49% when the search lost passages labelled as relevant.

![Overlap with exact search plotted against search time for low-, medium- and high-access users](results/timing_test_overlap_latency.png)

*Overlap with exact search against median search time, for all 16 settings we tested.*

## How the study was set up

- **Data.** We used 57,600 passages from [FiQA](https://sites.google.com/view/fiqa/), a financial question-answering dataset distributed with the BEIR benchmark, embedded with `all-mpnet-base-v2`.
- **Permissions.** FiQA has no access rules, so we built a synthetic organization with 20 departments, 60 roles and 100 users. On average, low-access users can read 5% of the corpus, medium-access users 22% and high-access users 83%.
- **Settings.** All settings were chosen on 500 development questions. The 648 test questions were used only to report results.
- **Answers.** Qwen2.5-7B-Instruct wrote the answers, and Phi-4 compared each one with the answer based on exact search. We also scored 50 development cases by hand to see how far the judge could be trusted.
- **Timing.** Every setting was timed in a single session on a reserved machine, using one CPU thread.

### Limitations

The permissions are synthetic, and the study covers one dataset, one embedding model, one answer model and one judge. "Preserved" means that two answers agree, not that either is correct. The judge's correctness scores proved unreliable, so we draw no conclusions from them. Each near-exact setting changed the retrieved passages for at most 22 of the 600 questions, too few to separate small differences between them.

## Repository layout

| Path | Contents |
|---|---|
| [`src/`](src) | Data preparation, the three strategies, timing and reports |
| [`src/rag/`](src/rag) | Answer generation, judging and statistical analysis |
| [`configs/config.yaml`](configs/config.yaml) | Experiment settings |
| [`notebooks/`](notebooks) | Colab notebooks for the GPU steps |
| [`results/`](results) | Reports, tables and plots |
| [`tests/`](tests) | Unit tests, including checks that no forbidden passage is returned |
| [`TIMELINE.md`](TIMELINE.md) | Project log, with the reasons behind each decision |

The most useful reports are:

- [Retrieval findings](results/retrieval_summary.md): the three strategies compared
- [Shared timing run](results/timing_test.md): search times for every setting
- [Answer results](results/TEST/README.md) and [breakdown by access level](results/TEST/section6/README.md)
- [Judge calibration](results/judge_human_calibration.md): how the AI judge compared with our own scores
- Individual test reports for [post-filtering](results/postfilter_test.md), [in-search filtering](results/in_search_test.md) and [per-role indexes](results/per_role_test.md)

## Running the code

The project uses Python 3.13. To install the pinned CPU packages and run the tests on Linux or macOS:

```bash
git clone https://github.com/atharvashahane28/access-control-rag.git
cd access-control-rag
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -m unittest discover -s tests
```

The tests run on small made-up examples and need neither the dataset nor a GPU. [SETUP.md](SETUP.md) has instructions for Windows.

The full experiments need several gigabytes of embeddings, indexes and saved results, which are not stored in this repository. Project members can restore them from a private checkpoint by following [SETUP.md](SETUP.md). With that data in place, each strategy runs in stages, and the development stage must finish before the test stage:

```bash
# Post-filtering
.venv/bin/python -m src.postfilter --stage dev
.venv/bin/python -m src.postfilter --stage test

# Per-role indexes
.venv/bin/python -m src.per_role --stage build
.venv/bin/python -m src.per_role --stage dev
.venv/bin/python -m src.per_role --stage test
.venv/bin/python -m src.per_role --stage memory
.venv/bin/python -m src.per_role --stage report

# In-search filtering
.venv/bin/python -m src.in_search --stage dev
.venv/bin/python -m src.in_search --stage test
.venv/bin/python -m src.in_search --stage report

# All strategies timed together
.venv/bin/python -m src.timing --session my-run
```

Finished results are protected, so a completed stage will not run again unless `--force` is given.

To rebuild the data from scratch, install `requirements.txt`, which adds the embedding libraries, and run `src.data`, `src.embed`, `src.organization` and `src.reference` in that order, followed by `src.postfilter --stage prepare`. That last step also needs the embedding model cached in `data/hf-cache/`. A GPU is recommended for the embedding step. Answer generation and judging ran on Google Colab GPUs and are described in the [notebook guide](notebooks/README.md).
