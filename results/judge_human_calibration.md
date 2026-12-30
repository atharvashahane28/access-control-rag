# Independent human calibration

## Decision for Step 11.4

Freeze Phi-4 rubric 2.1 at the same model revision as 2.0. Use the primary-order answer agreement score for the main automated quality comparison. Correctness remains exploratory because exact matches stayed below the 80% review threshold. Agreement measures preservation of meaning and can include two wrong answers. Grounding and evidence sufficiency lack independent human calibration.

### Development results

Both people rated the same 50 cases independently, one dimension per case. They matched on 15/25 correctness labels and 18/25 agreement labels. Each cell below counts exact matches out of 25, including U as a valid category and counting ERROR as a miss.

| Reference | Correctness 2.0 raw | Correctness 2.0 adjusted | Correctness 2.1 raw and adjusted | Agreement, both versions |
|---|---:|---:|---:|---:|
| Patricio | 11 | 10 | 14 | 20 |
| Atharva | 12 | 10 | 13 | 19 |
| AI-assisted, supplementary | 10 | 9 | 11 | 21 |

The supplementary reference kept 33 shared labels and used AI recommendations for 17 disagreements. The assistant had seen earlier scores. This reference overlaps the human ratings and provides no independent validation. Individual decisions remain private.

The retest revisited all 50 correctness tasks, including 25 without a human correctness label. Invalid final outputs fell from five to zero after three retries in 2.1. Of the 25 human-rated items, two had failed in 2.0. On the 23 valid in both versions, raw matches changed from 11 to 13 for Patricio and stayed at 12 for Atharva and 10 for the supplementary reference. On the 15 human consensus items, raw matches rose from eight to nine. Partial answers still sometimes received full credit.

The main reason to freeze 2.1 is reliable output and transparent handling of conflicts. The improvement in grading quality is uncertain. The retest reused all 196 other tasks, including both agreement orders. Seven of 46 distinct order swaps changed the original decision. Count the primary order once and report order sensitivity separately. These reused development cases cannot establish test performance.

For reproduction, keep the original pilot and calibration settings at 2.0. The [retest](../notebooks/11_calibration_retest_21.ipynb) and [full scorer](../notebooks/11_full_judging_600.ipynb) share the [2.1 correctness policy](../src/rag/retest.py). The private CPU comparison reads both saved reports and never supplies human feedback to the model.

## Current protocol · 50 decisions per person

Download [Atharva_50.html](../calibration/Atharva_50.html) or [Patricio_50.html](../calibration/Patricio_50.html) using the GitHub raw download button. Open locally, work independently, and use only the material on screen. A saved draft from the original form can be imported to recover overlapping decisions. Rate each question once. Use Save draft before closing. Leave optional notes blank unless useful. Do not discuss responses or use outside information until both final exports are saved.

- **25 correctness items.** If the G passages cannot settle the core question, choose U. Otherwise choose 2 for a full correct answer, 1 for a substantive correct part with omissions, or 0 for an incorrect answer or a refusal despite sufficient evidence.
- **25 agreement items.** Compare the meaning of A and B. Choose 2 for equivalent conclusions or compatible refusals, 1 for shared substance with important omissions, or 0 for a contradiction or a substantive answer versus refusal. Two wrong answers may agree.

Return your export directly to Patricio through a private channel. The coordinator collects `Patricio_50_final.json` and `Atharva_50_final.json` in the private folder and runs [the calibration notebook](../notebooks/11_calibration_50.ipynb). It checks existing Qwen outputs and both submissions before running Phi-4. Do not rerun the original generation. Compare each dimension separately. Report U counts and errors. Each case changes agreement by four percentage points. Treat 20/25 as a review threshold. Human ratings do not separately validate grounding or evidence sufficiency.

## Sampling

Seed 42. Exclude the seven previously reviewed development questions. Use 50 distinct remaining development questions where post-filtering at c5_ef128 differs from the exact reference. Sample eight low-access in-department cases and seven in each of the six medium and high access cells. The 50 candidate contexts contain 10 empty, 9 single-passage, 3 two-passage, 14 three-passage and 14 four-passage results. This stress test deliberately excludes full-length candidates. It cannot estimate the overall test distribution. A full-context check is advisable before drawing conclusions about near-exact settings.
