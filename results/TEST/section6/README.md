# Section 6 | Answer preservation on TEST

Each cell gives full agreement with exact permitted search as a percentage and a pointwise 95% user bootstrap interval. Each level has 200 pairs. The low, medium and high groups contain 17, 38 and 38 users respectively.

| Setting | Low | Medium | High |
|---|---:|---:|---:|
| in_search_ef128 | 99.0 [97.4, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| in_search_ef32 | 98.5 [96.7, 100.0] | 97.5 [94.7, 99.5] | 97.5 [94.7, 99.5] |
| per_role_ef32 | 99.5 [98.6, 100.0] | 99.0 [97.5, 100.0] | 98.0 [95.1, 100.0] |
| per_role_ef8 | 91.5 [86.9, 95.0] | 91.5 [88.1, 95.0] | 88.5 [83.8, 92.9] |
| postfilter_c500_ef512 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| postfilter_c5_ef32 | 82.0 [77.0, 86.4] | 83.5 [78.5, 88.0] | 94.0 [89.8, 97.4] |

[Access results](access.csv) include counts, proportions and the separate mean agreement score on a 0–2 scale. Mean intervals come from the original 2,000-draw summary. For proportions and Figure 5 we resample users within levels 20,000 times with seed 42. A perfect cell gives a degenerate bootstrap interval because resampling cannot introduce an unobserved miss.

## Which contexts changed?

Of 511 changed comparisons, 351 fully agree. The [length breakdown](changed_length.csv) gives 160/243 with five passages, 169/229 with one to four and 22/39 with none. All 39 empty answers trigger refusal flags. Among the 22 matches, 18 have both flags and four have only the candidate flag. The groups differ in composition. These rates cannot establish an effect of passage count.

When label recall fell, 50/102 agreed versus 299/403 with unchanged recall. Six improved. The stable-minus-falling gap was 25.2 percentage points (exploratory 95% interval 11.8 to 38.7). See [recall groups](recall_change.csv) and [contrasts](contrasts.csv). The latter reports the equivalent increase in misses. For each of six settings we compare high versus low within in-department questions and two question types versus in-department, weighting medium and high equally. Use the Bonferroni columns for these 18 comparisons in scope `all`. Reverse order is a separate sensitivity analysis.

[Figure 4](answer_latency.pdf) uses the shared CPU medians. [Figure 5](answer_recall.pdf) uses the [pointwise intervals](intervals.csv).

## Refusals and correctness

[Audit counts](audit.json) use exact trimmed, case-insensitive “Insufficient evidence.” for the correctness correction. Across all seven sources 62 sample IDs had positive credit on that answer, spanning 213 records after reuse. The [corrected means](correctness.csv) exclude undefined and invalid scores and are exploratory. The original calibration and raw scores remain frozen.

For agreement we compare the broader refusal flags against the reference. Of 90 one-sided comparisons, 12 received full credit (nine distinct answer pairs within sample). The [strict sensitivity check](strict.csv) removes all 12, leaving 339/511 on changed contexts and preserving the ranking. The qualitative review of those pairs was separate. No agreement scores were edited.

## CPU reproduction

From the repository root run `python -m src.rag.paper_analysis` with the original private checkpoint under `data/rag/`. It needs verified_judge/scores.csv, one step10_audit/generation/runs/*/answers.jsonl and TEST/publish/{meta.json,summary.csv,costs.csv}. The script checks TEST hashes and row alignment. It writes to a fresh TEST/section6 directory. For repeats specify `--output data/rag/TEST/new_folder`. Keep scores_corrected.csv and the private manifest local. The published files here contain aggregates only.

The historical notebook builders read frozen_retest.py to preserve the original 2.1 fingerprint. The current Python evaluator and this CPU analysis use the correction in retest.py. Apply the CPU analysis after replaying a historical notebook.
