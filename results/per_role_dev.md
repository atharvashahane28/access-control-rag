# Per-role indexes: dev

One HNSW index per role, holding only that role's passages. A request searches every role the user holds, merges the results, removes duplicates and keeps the best 5.

Setting chosen on the development questions: **ef32**, the fastest with at least 0.95 exact overlap at every access level (target met: **True**). Test results were not used to choose it.

Pairs per setting: 23,062. Timed pairs per setting: 700. Forbidden passages returned: **0**.

## Chosen setting by access level

| Level | Pairs | Exact overlap | Relevance recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 705 | 0.9940 | 0.6237 | 73.2% | 0.5658 | 5.000 | 0.0% | 0.0% | 0.084 | 0.166 |
| medium | 5,710 | 0.9916 | 0.5874 | 71.4% | 0.5397 | 5.000 | 0.0% | 0.0% | 0.212 | 0.331 |
| high | 16,647 | 0.9894 | 0.5166 | 69.4% | 0.4949 | 5.000 | 0.0% | 0.0% | 0.264 | 0.415 |

## All settings

| Setting | Low overlap | Medium overlap | High overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|
| ef8 | 0.9254 | 0.9246 | 0.9194 | 0.103 | 0.251 | 419.1 |
| ef32 | 0.9940 | 0.9916 | 0.9894 | 0.212 | 0.377 | 929.7 |
| ef128 | 1.0000 | 0.9995 | 0.9993 | 0.595 | 1.067 | 2394.8 |
| ef512 | 1.0000 | 1.0000 | 1.0000 | 1.915 | 3.090 | 5620.8 |

## Chosen setting by question type

| Level | Question type | Pairs | Exact overlap | Relevance recall@5 | Short | Empty | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| high | cross_department | 15,237 | 0.9894 | 0.5189 | 0.0% | 0.0% | 0.270 |
| high | in_department | 750 | 0.9819 | 0.5397 | 0.0% | 0.0% | 0.260 |
| high | mixed | 660 | 0.9970 | 0.4360 | 0.0% | 0.0% | 0.260 |
| low | in_department | 705 | 0.9940 | 0.6237 | 0.0% | 0.0% | 0.084 |
| medium | cross_department | 4,300 | 0.9927 | 0.5886 | 0.0% | 0.0% | 0.214 |
| medium | in_department | 1,229 | 0.9871 | 0.6037 | 0.0% | 0.0% | 0.211 |
| medium | mixed | 181 | 0.9967 | 0.4478 | 0.0% | 0.0% | 0.207 |

## Memory

| Indexes | Stored passages | RAM (MiB) | File size (MiB) |
|---|---:|---:|---:|
| One shared index | 57,600 | 183.9 | 183.7 |
| 60 role indexes | 1,208,234 | 3862.6 | 3853.3 |

Role indexes use 21.0 times the RAM of the shared index, because passages are stored once for every role that may see them. Building them took 975.8 s in total.

## How to read this

- **Exact overlap** is the share of the exact permitted top 5 that was found. **Relevance recall** is the share of permitted FiQA relevance labels that was found. They measure different things.
- Timing uses the post-filtering protocol: the same pairs and order, one CPU thread, 1 warm-up and 3 repeats. Timings from different machines must not be compared directly.
- Pairs share users and questions, so they are not independent.

![Overlap versus latency](per_role_dev_overlap_latency.png)

Full tables: `per_role_dev_summary.csv` and `per_role_dev_categories.csv`.
