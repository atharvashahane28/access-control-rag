# In-search filtering: dev

The shared HNSW index is searched with the user's permissions as a FAISS filter. The search still walks through forbidden passages to reach others, but never returns them. The filter does not make it search for longer, so results can be short.

Setting chosen on the development questions: **ef128**, the fastest with at least 0.95 exact overlap at every access level (target met: **True**). Test results were not used to choose it.

Pairs per setting: 23,062. Timed pairs per setting: 700. Forbidden passages returned: **0**.

## Chosen setting by access level

| Level | Pairs | Exact overlap | Relevance recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 705 | 0.9807 | 0.6195 | 72.8% | 0.5641 | 4.993 | 0.1% | 0.1% | 0.610 | 0.888 |
| medium | 5,710 | 0.9946 | 0.5885 | 71.5% | 0.5407 | 5.000 | 0.0% | 0.0% | 0.626 | 0.837 |
| high | 16,647 | 0.9985 | 0.5226 | 70.1% | 0.4999 | 5.000 | 0.0% | 0.0% | 0.616 | 0.814 |

## All settings

| Setting | Low overlap | Medium overlap | High overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|
| ef32 | 0.9271 | 0.9599 | 0.9876 | 0.237 | 0.469 | 811.7 |
| ef128 | 0.9807 | 0.9946 | 0.9985 | 0.619 | 0.837 | 2272.9 |
| ef512 | 0.9926 | 0.9992 | 1.0000 | 1.760 | 2.535 | 6430.3 |

## Chosen setting by question type

| Level | Question type | Pairs | Exact overlap | Relevance recall@5 | Short | Empty | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| high | cross_department | 15,237 | 0.9985 | 0.5251 | 0.0% | 0.0% | 0.623 |
| high | in_department | 750 | 0.9984 | 0.5497 | 0.0% | 0.0% | 0.607 |
| high | mixed | 660 | 1.0000 | 0.4360 | 0.0% | 0.0% | 0.608 |
| low | in_department | 705 | 0.9807 | 0.6195 | 0.1% | 0.1% | 0.610 |
| medium | cross_department | 4,300 | 0.9948 | 0.5894 | 0.0% | 0.0% | 0.612 |
| medium | in_department | 1,229 | 0.9928 | 0.6061 | 0.0% | 0.0% | 0.649 |
| medium | mixed | 181 | 1.0000 | 0.4478 | 0.0% | 0.0% | 0.601 |

## Memory

| Index | Stored passages | RAM (MiB) | File size (MiB) |
|---|---:|---:|---:|
| One shared index | 57,600 | 183.9 | 183.7 |

Each user also needs a permission filter of 7,200 bytes (one bit per passage), or 0.69 MiB for all 100 users.

## How to read this

- **Exact overlap** is the share of the exact permitted top 5 that was found. **Relevance recall** is the share of permitted FiQA relevance labels that was found. They measure different things.
- Timing uses the post-filtering protocol: the same pairs and order, one CPU thread, 1 warm-up and 3 repeats. Timings from different machines must not be compared directly.
- Pairs share users and questions, so they are not independent.

![Overlap versus latency](in_search_dev_overlap_latency.png)

Full tables: `in_search_dev_summary.csv` and `in_search_dev_categories.csv`.
