# HNSW post-filtering: test

One shared HNSW index over the existing normalized passage vectors; permissions are applied after candidate search. No retries, refilling, or exact fallback.

Development-selected configuration: **c500_ef512**. Development target met: **True**. Required overlap: 0.95 in every access level. Selected minimum development overlap: 0.9782.

Selection frozen at 2026-11-29T18:38:07.527229+00:00 before test strategy evaluation. All nine configurations were predeclared; test curves are descriptive, not a second tuning pass.

Pairs per configuration: 29,839. Timed pairs per configuration: 700. All quality outputs were checked for permissions and duplicates; unauthorized results across this sweep: **0**. Original test artifacts remained unchanged.

## Selected configuration by access level

| Level | Pairs | Exact overlap | Permitted-label Recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 909 | 0.9842 | 0.5989 | 73.3% | 0.5384 | 4.922 | 2.4% | 0.6% | 3.789 | 4.412 |
| medium | 7,284 | 0.9976 | 0.5711 | 72.4% | 0.5219 | 4.989 | 0.4% | 0.1% | 3.816 | 4.748 |
| high | 21,646 | 1.0000 | 0.5064 | 71.6% | 0.4778 | 5.000 | 0.0% | 0.0% | 3.801 | 4.802 |

## Full predeclared sweep

Overall timing percentiles weight the fixed timing sample; quality columns below are per-level means.

| Configuration | Low overlap | Medium overlap | High overlap | Minimum overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|---:|
| c5_ef32 | 0.5404 | 0.6251 | 0.8877 | 0.5404 | 0.395 | 0.494 | 810.8 |
| c5_ef128 | 0.5410 | 0.6263 | 0.8926 | 0.5410 | 1.121 | 1.446 | 2249.8 |
| c5_ef512 | 0.5410 | 0.6263 | 0.8926 | 0.5410 | 3.713 | 4.697 | 6399.6 |
| c25_ef32 | 0.8062 | 0.8765 | 0.9772 | 0.8062 | 0.406 | 0.535 | 810.8 |
| c25_ef128 | 0.8123 | 0.8837 | 0.9856 | 0.8123 | 1.136 | 1.455 | 2249.8 |
| c25_ef512 | 0.8128 | 0.8845 | 0.9858 | 0.8128 | 3.686 | 4.674 | 6399.6 |
| c100_ef128 | 0.9283 | 0.9725 | 0.9991 | 0.9283 | 0.565 | 1.390 | 2249.8 |
| c100_ef512 | 0.9305 | 0.9737 | 0.9993 | 0.9305 | 3.719 | 4.645 | 6399.6 |
| c500_ef512 | 0.9842 | 0.9976 | 1.0000 | 0.9842 | 3.807 | 4.758 | 6399.6 |

## Selected configuration by question category

| Level | Category | Pairs | Exact overlap | Permitted-label Recall@5 | Short | Empty | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| high | cross_department | 19,828 | 1.0000 | 0.5090 | 0.0% | 0.0% | 3.840 | 4.778 |
| high | in_department | 984 | 1.0000 | 0.5204 | 0.0% | 0.0% | 3.650 | 4.785 |
| high | mixed | 834 | 1.0000 | 0.4295 | 0.0% | 0.0% | 3.837 | 4.861 |
| low | in_department | 909 | 0.9842 | 0.5989 | 2.4% | 0.6% | 3.789 | 4.412 |
| medium | cross_department | 5,466 | 0.9976 | 0.5721 | 0.4% | 0.0% | 3.759 | 4.972 |
| medium | in_department | 1,588 | 0.9974 | 0.5848 | 0.4% | 0.1% | 3.824 | 4.584 |
| medium | mixed | 230 | 1.0000 | 0.4531 | 0.0% | 0.0% | 3.853 | 4.685 |

## Matched exact-search request timings

| Level | Timed pairs | Exact p50 ms | Exact p95 ms | Mean permitted passages scored |
|---|---:|---:|---:|---:|
| low | 100 | 0.973 | 1.245 | 2734.2 |
| medium | 300 | 4.935 | 6.971 | 12378.1 |
| high | 300 | 20.009 | 21.501 | 47733.0 |

## Protocol, provenance, and interpretation

- HNSW M=32, efConstruction=200; seed=42; build/search CPU threads=1.
- Shared index build time: 92.09 s. Serialized index size: 192,621,922 bytes (183.7 MiB). Serialized size is NOT process RAM; timing exact indexes are built one user at a time.
- Development preparation embedded 500 queries only, on cuda:0; pinned model revision: e8c3b32edf5434bc2275fc9bab85f82640a19130. Passage vectors, test-query vectors, organization, and test reference are hash-protected and were not regenerated.
- Timing sample: up to 100 pairs per observed access-level/category stratum. Ordering is seeded, blocked by user to bound RAM, and randomized within each user for each phase. All methods use the identical sample and schedule.
- Each request has 1 warm-up and 3 measured repetitions. Percentiles are computed over per-pair median times. Timing includes fresh search, filtering, and global-row mapping; excludes index construction, embedding, I/O, and metric scoring. Candidate caches are used only for untimed quality evaluation. These are warm sequential requests, not service/concurrency measurements.
- HNSW distance counts come from a separate untimed FAISS statistics pass. Exact counts are the number of permitted vectors scored per request; neither includes warm-up work.
- Selection minimizes development p50 among configurations meeting the overlap target in every access level; ties prefer fewer candidates, then smaller efSearch. If none meets it, selection maximizes the minimum level overlap, then minimizes latency, candidates, and efSearch. An unmet target is reported, not repaired by tuning on test outcomes.
- Exact overlap is strict passage-ID recovery of the saved permitted top five (or all reference results when fewer exist). Tied vector scores may admit equivalent neighbors with different IDs. Permitted-label recall measures a different property. Missing results are represented by -1/-inf padding and are never treated as corpus rows.
- Pair-weighted means use all eligible pairs; groups are unequal and repeated users/questions are correlated. No confidence intervals or answer-quality claims are made. The test exact baseline was already examined in the prior milestone; HNSW configuration selection uses development only.

![Exact overlap versus latency](postfilter_test_overlap_latency.png)

![Short-result rates](postfilter_test_short_results.png)

All configurations' access-level/category aggregates: `postfilter_test_summary.csv` and `postfilter_test_categories.csv`. Raw metrics, top-k results, timing samples, selection, index, and provenance remain under ignored data/benchmarks/postfilter/.
