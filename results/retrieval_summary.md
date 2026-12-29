# Retrieval findings (Step 8)

How much each strategy loses against exact search over the same permitted passages, and which users lose most. Test set: 648 questions, 100 users, 29,839 question-user pairs. No strategy returned a forbidden passage.

## Operating points

Two settings per strategy go into the answer experiments. **Lossy** is the cheapest setting tried. **Near-exact** is the setting frozen on development data (fastest with at least 0.95 overlap at every access level). Both rules use development results or the settings grid only, never test results.

Exact overlap (share of the exact permitted top 5 that was found), on test:

| Strategy | Kind | Setting | Low access | Medium | High |
|---|---|---|---:|---:|---:|
| Post-filtering | lossy | 5 candidates, efSearch 32 | 0.540 | 0.625 | 0.888 |
| Post-filtering | near-exact | 500 candidates, efSearch 512 | 0.984 | 0.998 | 1.000 |
| In-search filtering | lossy | efSearch 32 | 0.935 | 0.965 | 0.989 |
| In-search filtering | near-exact | efSearch 128 | 0.985 | 0.995 | 1.000 |
| Per-role indexes | lossy | efSearch 8 | 0.926 | 0.922 | 0.921 |
| Per-role indexes | near-exact | efSearch 32 | 0.995 | 0.991 | 0.990 |

Machine-readable version: `operating_points.json`.

## Findings

**1. Every strategy can get close to exact search.** At the near-exact settings, overlap is at least 0.98 at every access level.

**2. Cheap post-filtering hurts low-access users most.** At its lossy setting it finds 0.540 of the exact top 5 for low-access users and 0.888 for high-access users. Most candidates are forbidden to a low-access user, so few or none are left after filtering.

**3. In-search filtering narrows that gap but does not close it.** The two lossy settings of post-filtering and in-search filtering do the same search work (about 811 distance computations per request), but in-search filtering can keep any permitted passage it meets on the way.

**4. Per-role indexes treat access levels almost equally.** The price is memory: 3,863 MiB of RAM against 184 MiB for the shared index, 21 times as much.

**5. The fastest method depends on how much a user can see.** All strategies were timed in one session on one machine ([timing report](timing_test.md)). At the near-exact settings:

| Method | p50 low access | p50 medium | p50 high | RAM to serve all 100 users |
|---|---:|---:|---:|---:|
| Exact search, one index per user | 0.32 ms | 1.90 ms | 7.23 ms | 7,225 MiB |
| Post-filtering | 1.66 ms | 1.67 ms | 1.65 ms | 185 MiB |
| In-search filtering | 0.49 ms | 0.50 ms | 0.48 ms | 185 MiB |
| Per-role indexes | 0.08 ms | 0.20 ms | 0.21 ms | 3,863 MiB |

- In-search filtering is about 3.4 times faster than post-filtering with the same memory.
- For low-access users, exact search is faster than both strategies on the shared index and misses nothing. For high-access users it is the slowest.
- Memory for exact search is calculated from each user's permitted vectors. Index sizes for the other strategies are measured.

### What goes wrong at the lossy settings

Each cell gives low / medium / high access.

| Strategy | Pairs missing part of the exact top 5 | Short results | Empty results | Change in relevance recall@5 |
|---|---:|---:|---:|---:|
| Post-filtering | 72.2% / 64.6% / 25.8% | 71.8% / 64.1% / 23.8% | 18.0% / 12.3% / 2.4% | -0.144 / -0.102 / -0.022 |
| In-search filtering | 18.2% / 11.7% / 4.7% | 0.4% / 0.0% / 0.0% | 0.1% / 0.0% / 0.0% | -0.012 / -0.008 / -0.003 |
| Per-role indexes | 25.7% / 26.1% / 26.5% | 0.0% / 0.0% / 0.0% | 0.0% / 0.0% / 0.0% | -0.038 / -0.035 / -0.037 |

Relevance recall is the share of permitted FiQA relevance labels found; the change is against exact search.

### Question type

Exact overlap at the lossy settings:

| Strategy | Low, in-dept | Medium, in-dept | Medium, cross-dept | High, in-dept | High, cross-dept |
|---|---:|---:|---:|---:|---:|
| Post-filtering | 0.540 | 0.608 | 0.627 | 0.930 | 0.883 |
| In-search filtering | 0.935 | 0.964 | 0.965 | 0.991 | 0.989 |
| Per-role indexes | 0.926 | 0.920 | 0.922 | 0.927 | 0.920 |

Loss follows access level much more than question type. On in-department questions alone, post-filtering still shows the same order of low, medium and high access. Low-access users have no cross-department questions, so that comparison only exists for medium and high access.

## Limits

- These are retrieval results. Whether the losses change the answers is the next experiment.
- Lossy in-search filtering changes the passages for few pairs, so an effect on its answers will be hard to detect in a sample of a few hundred.
- The lossy settings do not have equal overlap. Compare how loss is spread across users, not only its size.
- Pairs share users and questions, so they are not independent. These are descriptive means.
- Speeds are for one CPU thread, one request at a time, with everything already in memory. They do not include embedding the question.

Full reports: [post-filtering](postfilter_test.md), [in-search filtering](in_search_test.md), [per-role indexes](per_role_test.md).
