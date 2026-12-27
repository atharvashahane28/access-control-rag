# Shared timing run: test

All strategies and exact search, timed in turns in one session on one machine. Use these numbers, not the separate reports, to compare speed.

- **CPU:** AMD EPYC 7453 28-Core Processor, one thread. FAISS options: OPTIMIZE DD AVX2.
- **Protocol:** 5 rounds in random order; 700 pairs per setting; per round 1 warm-up and 3 timed repeats.
- **Check:** at least 100.0% of each setting's results equal the saved ones. Forbidden passages returned: 0.

| Strategy | Setting | Overlap low / med / high | p50 ms low / med / high | p50 ms, all pairs (fastest to slowest round) | p95 ms | Mean distance computations |
|---|---|---|---|---|---:|---:|
| Exact search |  | 1.000 / 1.000 / 1.000 | 0.32 / 1.90 / 7.23 | 2.28 (2.27 to 2.38) | 7.54 | 26,153 |
| Post-filtering | c25_ef32 | 0.806 / 0.876 / 0.977 | 0.17 / 0.18 / 0.19 | 0.18 (0.18 to 0.19) | 0.23 | 811 |
| Post-filtering | c5_ef32 | 0.540 / 0.625 / 0.888 | 0.17 / 0.19 / 0.19 | 0.18 (0.18 to 0.19) | 0.24 | 811 |
| Post-filtering | c5_ef128 | 0.541 / 0.626 / 0.893 | 0.50 / 0.51 / 0.50 | 0.50 (0.50 to 0.52) | 0.63 | 2,250 |
| Post-filtering | c25_ef128 | 0.812 / 0.884 / 0.986 | 0.50 / 0.51 / 0.50 | 0.50 (0.50 to 0.51) | 0.63 | 2,250 |
| Post-filtering | c100_ef128 | 0.928 / 0.973 / 0.999 | 0.52 / 0.53 / 0.52 | 0.52 (0.51 to 0.59) | 0.65 | 2,250 |
| Post-filtering | c5_ef512 | 0.541 / 0.626 / 0.893 | 1.55 / 1.57 / 1.54 | 1.55 (1.55 to 1.70) | 1.92 | 6,400 |
| Post-filtering | c25_ef512 | 0.813 / 0.885 / 0.986 | 1.56 / 1.57 / 1.55 | 1.56 (1.55 to 1.59) | 1.92 | 6,400 |
| Post-filtering | c100_ef512 | 0.930 / 0.974 / 0.999 | 1.57 / 1.58 / 1.56 | 1.57 (1.56 to 1.65) | 1.94 | 6,400 |
| Post-filtering | c500_ef512 | 0.984 / 0.998 / 1.000 | 1.66 / 1.67 / 1.65 | 1.66 (1.65 to 1.73) | 2.04 | 6,400 |
| In-search filtering | ef32 | 0.935 / 0.965 / 0.989 | 0.15 / 0.16 / 0.16 | 0.16 (0.16 to 0.17) | 0.21 | 811 |
| In-search filtering | ef128 | 0.985 / 0.995 / 1.000 | 0.49 / 0.50 / 0.48 | 0.49 (0.49 to 0.50) | 0.61 | 2,250 |
| In-search filtering | ef512 | 0.998 / 1.000 / 1.000 | 1.56 / 1.57 / 1.54 | 1.56 (1.53 to 1.64) | 1.93 | 6,400 |
| Per-role indexes | ef8 | 0.926 / 0.922 / 0.921 | 0.05 / 0.10 / 0.10 | 0.08 (0.08 to 0.08) | 0.15 | 422 |
| Per-role indexes | ef32 | 0.995 / 0.991 / 0.990 | 0.08 / 0.20 / 0.21 | 0.18 (0.18 to 0.19) | 0.32 | 939 |
| Per-role indexes | ef128 | 1.000 / 0.999 / 1.000 | 0.18 / 0.51 / 0.59 | 0.50 (0.50 to 0.51) | 0.84 | 2,415 |
| Per-role indexes | ef512 | 1.000 / 1.000 / 1.000 | 0.46 / 1.41 / 1.81 | 1.49 (1.47 to 1.50) | 2.39 | 5,688 |

## How to read this

- **Overlap** is the share of the exact permitted top 5 found on the full test set. Latency comes from the timed pairs, which are balanced over access level and question type.
- **Setting:** `c` is the number of post-filtering candidates, `ef` is efSearch (search effort).
- Each value is the median round. If the ranges of two settings overlap, treat them as equally fast.
- **Exact search** scans only the user's permitted passages, using an index built beforehand for each user. Building it is not timed.
- Times cover the search, filtering and merging of one request, not embedding the question.

![Overlap versus latency](timing_test_overlap_latency.png)

Lines join the settings that no faster setting of the same strategy beats. Full table: `timing_test_summary.csv`.
