# Step 11.4 · Phi-4 scoring for 600 test pairs

## Current status

Step 11.4 freezes microsoft/phi-4 with rubric 2.1. See the [development findings](judge_human_calibration.md). Use answer agreement as the primary automated measure and correctness as exploratory. [Step 12](TEST/README.md) reports the completed held-out evaluation. The two switches remain off by default.

The notebook uses the same model revision as calibration. The correctness rule, parser, single retry and conflict handling come from the frozen retest module. The shared inference engine allows up to 384 output tokens for all metrics. The other three prompts retain v2.0 wording and have no retries. Their development decisions were reused from the original 256-token run. A rubric or code change creates a separate checkpoint directory.

## Colab

Use the Professional account. Open `11_full_judging_600.ipynb` in `CSC2508 - Access Control RAG/11.4 - Full judging - 600 pairs`. This self-contained notebook reads Step 10 in place. No script installation or manual answer copy is required.

1. **CPU input check.** Leave both switches off. Section 1 verifies the frozen sample in `10 - Answer generation/600 pairs/inputs` and the separate private `inputs/gold.json` in Step 11.4. Expect 600 pairs.
2. **CPU planning.** After Step 10 finishes and syncs, section 2 verifies the context bundle, generation code version, pair checkpoints, answers and manifest. Missing or inconsistent artifacts stop the notebook. Record the actual number of distinct tasks by metric before reserving compute. Allow at most one extra call per distinct correctness task.
3. **Reproducing the full run.** After checking calibration and budget, use one fresh BF16 GPU with at least 34 GiB free. Set CALIBRATION_REVIEWED and RUN_JUDGE to True in section 1, then run sections 1–3. Use one writer. After an interruption rerun with the same inputs. Valid checkpoints are reused. A corrupt checkpoint or oversized prompt stops the run for investigation. Never truncate evidence silently.
4. **CPU review.** After Drive syncs, disconnect the GPU. Start a fresh CPU session with both switches off. Run sections 1–2, set VERIFY_FINISHED to True in section 4 and run that section. Verification compares the saved tables and manifests without loading the model.

## Interpretation

The v2 rubric assesses sufficiency from permitted relevant passages, correctness from those passages and the answer, and grounding from the actual retrieved text and answer. Agreement compares the candidate with the exact-context answer in two orders. Neither reviewer labels nor retrieval settings are sent to Phi-4. Identical grading requests share one checkpoint. Repeated comparisons share the same randomized primary order.

Expect 4,200 rows keyed by sample_id and source. Reference rows have no agreement task. Report the primary order once for the 3,600 strategy comparisons. Use reverse scores for order sensitivity, excluding identical orders. Avoid counting reused decisions or repeated users as independent observations. Human calibration covers only correctness and agreement.

Each private runs subfolder contains numbered checkpoints, judgments.jsonl and meta.json for raw calls, scores.jsonl with task indices, scores.csv for analysis and scores_meta.json for checksums and coverage. Join task indices to judgments.jsonl for reasons and errors. Keep raw and adjusted scores separate. CSV U indicates unscorable correctness, ERROR indicates a failed judgment, and NA indicates no comparison. Inspect invalid responses, order flags, generation flags, refusals and overrides before reporting. Measure exact overlap and relevance recall separately.

The score manifest distinguishes unique tasks, total inference calls including retries, retries and tasks still invalid after parsing. Each raw record retains all attempts and the final response. A failed correctness task stays ERROR. A conflict between sufficiency and correctness adds a review flag and preserves the raw correctness value in both columns. Other metric adjustments follow the earlier policy. Report U and ERROR separately.

## Local reproduction

Use the matching repository and restored checkpoint. Run `python -m src.rag.export_judge_test`, then `python -m src.rag.build_full_judge`. The exporter verifies the seeded assignments, label count and permissions. Keep `data/rag/judge_test_600/gold.json` private and separate from generation. The scripts snapshot is for reproduction within the repository. The notebook pins the evidence hash and the Step 10 notebook version. Run `python -m unittest discover -s tests -v` with mock inference before replacing any snapshot.
