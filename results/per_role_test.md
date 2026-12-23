# Per-role indexes: test

One HNSW index per role, holding only that role's passages. A request searches every role the user holds, merges the results, removes duplicates and keeps the best 5.

Setting chosen on the development questions: **ef32**, the fastest with at least 0.95 exact overlap at every access level (target met: **True**). Test results were not used to choose it.

Pairs per setting: 29,839. Timed pairs per setting: 700. Forbidden passages returned: **0**.

## Chosen setting by access level

| Level | Pairs | Exact overlap | Relevance recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 909 | 0.9949 | 0.5951 | 72.8% | 0.5343 | 5.000 | 0.0% | 0.0% | 0.092 | 0.121 |
| medium | 7,284 | 0.9909 | 0.5661 | 71.8% | 0.5181 | 5.000 | 0.0% | 0.0% | 0.203 | 0.344 |
| high | 21,646 | 0.9898 | 0.4995 | 70.7% | 0.4719 | 5.000 | 0.0% | 0.0% | 0.234 | 0.400 |

## All settings

| Setting | Low overlap | Medium overlap | High overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|
| ef8 | 0.9259 | 0.9219 | 0.9206 | 0.094 | 0.197 | 422.2 |
| ef32 | 0.9949 | 0.9909 | 0.9898 | 0.196 | 0.375 | 939.2 |
| ef128 | 0.9998 | 0.9993 | 0.9997 | 0.596 | 1.175 | 2414.8 |
| ef512 | 1.0000 | 1.0000 | 0.9999 | 1.719 | 2.871 | 5688.2 |

## Chosen setting by question type

| Level | Question type | Pairs | Exact overlap | Relevance recall@5 | Short | Empty | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| high | cross_department | 19,828 | 0.9899 | 0.5020 | 0.0% | 0.0% | 0.262 |
| high | in_department | 984 | 0.9909 | 0.5107 | 0.0% | 0.0% | 0.216 |
| high | mixed | 834 | 0.9875 | 0.4252 | 0.0% | 0.0% | 0.215 |
| low | in_department | 909 | 0.9949 | 0.5951 | 0.0% | 0.0% | 0.092 |
| medium | cross_department | 5,466 | 0.9907 | 0.5669 | 0.0% | 0.0% | 0.205 |
| medium | in_department | 1,588 | 0.9907 | 0.5797 | 0.0% | 0.0% | 0.204 |
| medium | mixed | 230 | 0.9948 | 0.4531 | 0.0% | 0.0% | 0.200 |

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

![Overlap versus latency](per_role_test_overlap_latency.png)

Full tables: `per_role_test_summary.csv` and `per_role_test_categories.csv`.
