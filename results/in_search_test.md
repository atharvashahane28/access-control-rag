# In-search filtering: test

The shared HNSW index is searched with the user's permissions as a FAISS filter. The search still walks through forbidden passages to reach others, but never returns them. The filter does not make it search for longer, so results can be short.

Setting chosen on the development questions: **ef128**, the fastest with at least 0.95 exact overlap at every access level (target met: **True**). Test results were not used to choose it.

Pairs per setting: 29,839. Timed pairs per setting: 700. Forbidden passages returned: **0**.

## Chosen setting by access level

| Level | Pairs | Exact overlap | Relevance recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 909 | 0.9855 | 0.5962 | 72.9% | 0.5363 | 4.997 | 0.3% | 0.0% | 1.001 | 1.232 |
| medium | 7,284 | 0.9951 | 0.5688 | 72.1% | 0.5206 | 5.000 | 0.0% | 0.0% | 1.002 | 1.229 |
| high | 21,646 | 0.9998 | 0.5062 | 71.5% | 0.4777 | 5.000 | 0.0% | 0.0% | 0.979 | 1.237 |

## All settings

| Setting | Low overlap | Medium overlap | High overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|
| ef32 | 0.9353 | 0.9650 | 0.9888 | 0.193 | 0.294 | 810.8 |
| ef128 | 0.9855 | 0.9951 | 0.9998 | 0.992 | 1.231 | 2249.8 |
| ef512 | 0.9980 | 0.9995 | 1.0000 | 2.155 | 3.402 | 6399.6 |

## Chosen setting by question type

| Level | Question type | Pairs | Exact overlap | Relevance recall@5 | Short | Empty | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| high | cross_department | 19,828 | 0.9998 | 0.5087 | 0.0% | 0.0% | 1.014 |
| high | in_department | 984 | 1.0000 | 0.5204 | 0.0% | 0.0% | 0.965 |
| high | mixed | 834 | 1.0000 | 0.4295 | 0.0% | 0.0% | 0.968 |
| low | in_department | 909 | 0.9855 | 0.5962 | 0.3% | 0.0% | 1.001 |
| medium | cross_department | 5,466 | 0.9947 | 0.5698 | 0.0% | 0.0% | 0.997 |
| medium | in_department | 1,588 | 0.9960 | 0.5823 | 0.0% | 0.0% | 1.013 |
| medium | mixed | 230 | 1.0000 | 0.4531 | 0.0% | 0.0% | 0.997 |

## Memory

| Index | Stored passages | RAM (MiB) | File size (MiB) |
|---|---:|---:|---:|
| One shared index | 57,600 | 183.9 | 183.7 |

Each user also needs a permission filter of 7,200 bytes (one bit per passage), or 0.69 MiB for all 100 users.

## How to read this

- **Exact overlap** is the share of the exact permitted top 5 that was found. **Relevance recall** is the share of permitted FiQA relevance labels that was found. They measure different things.
- Timing uses the post-filtering protocol: the same pairs and order, one CPU thread, 1 warm-up and 3 repeats. Timings from different machines must not be compared directly.
- Pairs share users and questions, so they are not independent.

![Overlap versus latency](in_search_test_overlap_latency.png)

Full tables: `in_search_test_summary.csv` and `in_search_test_categories.csv`.
