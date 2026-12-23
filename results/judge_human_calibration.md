# Independent human calibration

## Current protocol · 50 decisions per person

Download [Atharva_50.html](../calibration/Atharva_50.html) or [Patricio_50.html](../calibration/Patricio_50.html) using the GitHub raw download button. Open locally, work independently, and use only the material on screen. A saved draft from the original form can be imported to recover overlapping decisions. Rate each question once. Use Save draft before closing. Leave optional notes blank unless useful. Do not discuss responses or use outside information until both final exports are saved.

- **25 correctness items.** If the G passages cannot settle the core question, choose U. Otherwise choose 2 for a full correct answer, 1 for a substantive correct part with omissions, or 0 for an incorrect answer or a refusal despite sufficient evidence.
- **25 agreement items.** Compare the meaning of A and B. Choose 2 for equivalent conclusions or compatible refusals, 1 for shared substance with important omissions, or 0 for a contradiction or a substantive answer versus refusal. Two wrong answers may agree.

Return your export directly to Patricio through a private channel. The coordinator collects `Patricio_50_final.json` and `Atharva_50_final.json` in the private folder and runs [the calibration notebook](../notebooks/11_calibration_50.ipynb). It checks existing Qwen outputs and both submissions before running Phi-4. Do not rerun the original generation. Compare each dimension separately. Report U counts and errors. Each case changes agreement by four percentage points. Treat 20/25 as a review threshold. Human ratings do not separately validate grounding or evidence sufficiency.

## Sampling

Seed 42. Exclude the seven previously reviewed development questions. Use 50 distinct remaining development questions where post-filtering at c5_ef128 differs from the exact reference. Sample eight low-access in-department cases and seven in each of the six medium and high access cells. The 50 candidate contexts contain 10 empty, 9 single-passage, 3 two-passage, 14 three-passage and 14 four-passage results. This stress test deliberately excludes full-length candidates. It cannot estimate the overall test distribution. A full-context check is advisable before drawing conclusions about near-exact settings.
