# Step 12 | Held-out test analysis

**In-search ef128 preserved the exact permitted answer on 598 of 600 pairs**, with a median retrieval time of 0.490 ms versus 2.281 ms for exact search. These held-out results use Qwen2.5-7B-Instruct and Phi-4 rubric 2.1 on 600 distinct questions across 93 users, with 200 pairs per access level.

![Answer preservation, CPU latency and serving memory](tradeoffs.png)

| Retrieval setting | Full agreement | Mean score / 2 | Median ms | p95 ms | MiB |
|---|---:|---:|---:|---:|---:|
| Exact permitted reference | Baseline | - | 2.281 | 7.539 | 7,225 |
| In-search ef128 | 598/600 | 1.995 | 0.490 | 0.614 | 185 |
| In-search ef32 | 587/600 | 1.965 | 0.162 | 0.212 | 185 |
| Post-filter c500 ef512 | 600/600 | 2.000 | 1.664 | 2.040 | 185 |
| Post-filter c5 ef32 | 519/600 | 1.782 | 0.184 | 0.235 | 185 |
| Per-role ef32 | 593/600 | 1.982 | 0.185 | 0.317 | 3,863 |
| Per-role ef8 | 543/600 | 1.853 | 0.084 | 0.151 | 3,863 |

[Trade-offs](tradeoffs.csv) and [paired differences](paired_full_rate_differences.csv) are aggregate TEST exports. The Drive package also includes index.html for breakdowns by policy, access level and context.

The recommended default is in-search ef128 when preserving the exact permitted answer and using a small shared index are priorities. In-search ef32 reduces retrieval time further. No numeric acceptance threshold was chosen.

## Where differences matter

In-search ef32 beat post-filter c5 ef32 by 11.33 percentage points in full agreement (adjusted interval 8.18 to 15.14). The gap between in-search ef128 and post-filter c500 ef512 was only -0.33 points (-1.27 to 0.00). This does not establish a quality advantage or equivalence. At low, medium and high access, post-filter c5 ef32 preserved 82%, 83.5% and 94% of answers. The corresponding in-search ef128 rates were 99%, 100% and 100%. Question composition varies by access level.

## Reading the results

On 600 pairs, in-search ef128 had 598 full agreements, one partial match and one disagreement. Post-filter c500 ef512 led with 600 full matches at 3.4 times the retrieval latency. Per-role ef8 was fastest but used about 21 times the shared index memory. Zero observed permission violations in the retrieval checks is a sample result.

Each tradeoffs.csv agreement column counts full matches out of 600. Raw and adjusted results are shown in both orders. The adjusted primary comparison uses the frozen policy including identical-answer handling. Of 3,600 comparisons, 3,089 reused the reference because passages were identical. Of the 511 remaining comparisons, 351 got full credit. Changed subsets vary by setting. Among 451 rows with distinct orders, 75 adjusted decisions and 86 raw decisions changed when reversed. These are rows, not independent calls. The ordering of the six settings by full matches held in all four views.

Use the context and sensitivity filters for changed passages and changed passages without a length cap hit on either side. Capped answers affect 77 of 511 changed comparisons. The uncapped filter selects on output length. Semantic agreement does not establish correctness.

The correctness audit found positive credit for 62 distinct bare refusals (213 records including reuse). Do not use correctness to rank strategies. In a separate sensitivity check, withholding full agreement from all 12 matches with only one refusal flag leaves the ranking unchanged (339/511 matches on changed contexts). These checks preserve the frozen scores.

Six failed grounding tasks affect 29 rows. Missing scores are excluded per metric.

For changed contexts, excluding either-side cap hits left 434 comparisons. Mean agreement for lossy in-search moved from 1.571 to 1.533, post-filtering from 1.518 to 1.531 and per-role from 1.432 to 1.466. The first two conditional means are very close. This subset is selected by answer length. The human calibration used only 25 cases per dimension and did not independently validate grounding.

## Uncertainty and timing

The paired_full_rate_differences.csv contrasts are exploratory first minus second proportions. Each bootstrap draw resamples 93 users within their access levels, preserves all matched strategies per question and retains equal level weights. Seed 42. The 20,000 percentile draws use Bonferroni limits across 15 comparisons for nominal 95% family coverage. Very sparse differences yield unstable or boundary intervals. Do not claim equivalence. Dashboard intervals are pointwise.

The downloaded retrieval_costs.csv matched the tracked file after newline normalization. costs.csv contains level-specific latencies. tradeoffs.csv uses pooled timing medians from results/timing_test_summary.csv, not averages of level medians. The shared CPU session timed 700 pairs per setting in five rounds. These are retrieval measurements separate from the 600 generation pairs. Memory estimates cover serving all users. Exact search uses prebuilt per-user indexes. Search latency excludes index construction, question embedding and both LLMs.

See [Section 6](section6/README.md) for agreement intervals by access level, figures, the refusal audit and corrected exploratory correctness scores.
