# HNSW post-filtering: dev

One shared HNSW index over the existing normalized passage vectors; permissions are applied after candidate search. No retries, refilling, or exact fallback.

Development-selected configuration: **c500_ef512**. Development target met: **True**. Required overlap: 0.95 in every access level. Selected minimum development overlap: 0.9782.

Selection frozen at 2026-11-29T18:38:07.527229+00:00 before test strategy evaluation. All nine configurations were predeclared; test curves are descriptive, not a second tuning pass.

Pairs per configuration: 23,062. Timed pairs per configuration: 700. All quality outputs were checked for permissions and duplicates; unauthorized results across this sweep: **0**. Original test artifacts remained unchanged.

## Selected configuration by access level

| Level | Pairs | Exact overlap | Permitted-label Recall@5 | Hit@5 | nDCG@5 | Mean returned | Short | Empty | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 705 | 0.9782 | 0.6195 | 72.8% | 0.5646 | 4.896 | 2.8% | 0.9% | 3.671 | 4.731 |
| medium | 5,710 | 0.9967 | 0.5904 | 71.7% | 0.5422 | 4.985 | 0.4% | 0.1% | 3.862 | 4.776 |
| high | 16,647 | 0.9999 | 0.5227 | 70.1% | 0.4999 | 5.000 | 0.0% | 0.0% | 3.786 | 4.568 |

## Full predeclared sweep

Overall timing percentiles weight the fixed timing sample; quality columns below are per-level means.

| Configuration | Low overlap | Medium overlap | High overlap | Minimum overlap | p50 ms | p95 ms | Mean distance computations |
|---|---:|---:|---:|---:|---:|---:|---:|
| c5_ef32 | 0.5291 | 0.6092 | 0.8807 | 0.5291 | 0.403 | 0.521 | 811.7 |
| c5_ef128 | 0.5288 | 0.6099 | 0.8854 | 0.5288 | 1.146 | 1.515 | 2272.9 |
| c5_ef512 | 0.5288 | 0.6100 | 0.8861 | 0.5288 | 3.725 | 4.627 | 6430.3 |
| c25_ef32 | 0.8119 | 0.8813 | 0.9777 | 0.8119 | 0.397 | 0.506 | 811.7 |
| c25_ef128 | 0.8221 | 0.8915 | 0.9865 | 0.8221 | 1.135 | 1.454 | 2272.9 |
| c25_ef512 | 0.8216 | 0.8917 | 0.9877 | 0.8216 | 3.706 | 4.580 | 6430.3 |
| c100_ef128 | 0.9294 | 0.9709 | 0.9975 | 0.9294 | 1.154 | 1.479 | 2272.9 |
| c100_ef512 | 0.9305 | 0.9719 | 0.9988 | 0.9305 | 3.821 | 4.739 | 6430.3 |
| c500_ef512 | 0.9782 | 0.9967 | 0.9999 | 0.9782 | 3.815 | 4.715 | 6430.3 |

## Selected configuration by question category

| Level | Category | Pairs | Exact overlap | Permitted-label Recall@5 | Short | Empty | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| high | cross_department | 15,237 | 0.9999 | 0.5251 | 0.0% | 0.0% | 3.737 | 4.569 |
| high | in_department | 750 | 1.0000 | 0.5497 | 0.0% | 0.0% | 3.776 | 4.657 |
| high | mixed | 660 | 1.0000 | 0.4360 | 0.0% | 0.0% | 3.853 | 4.509 |
| low | in_department | 705 | 0.9782 | 0.6195 | 2.8% | 0.9% | 3.671 | 4.731 |
| medium | cross_department | 4,300 | 0.9971 | 0.5915 | 0.4% | 0.1% | 3.800 | 4.782 |
| medium | in_department | 1,229 | 0.9948 | 0.6077 | 0.7% | 0.1% | 3.937 | 4.885 |
| medium | mixed | 181 | 1.0000 | 0.4478 | 0.0% | 0.0% | 3.825 | 4.578 |

## Matched exact-search request timings

| Level | Timed pairs | Exact p50 ms | Exact p95 ms | Mean permitted passages scored |
|---|---:|---:|---:|---:|
| low | 100 | 0.962 | 1.167 | 2649.4 |
| medium | 300 | 5.011 | 7.025 | 12362.7 |
| high | 300 | 20.102 | 22.530 | 47749.4 |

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

![Exact overlap versus latency](postfilter_dev_overlap_latency.png)

![Short-result rates](postfilter_dev_short_results.png)

All configurations' access-level/category aggregates: `postfilter_dev_summary.csv` and `postfilter_dev_categories.csv`. Raw metrics, top-k results, timing samples, selection, index, and provenance remain under ignored data/benchmarks/postfilter/.
