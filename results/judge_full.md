# Step 11.4 · Phi-4 scoring for 600 test pairs

## Current status

Prepared for later use. No test answers or scores have been generated. Finish the human calibration review first. If the rubric or model changes, rebuild and revalidate this notebook before scoring.

## Colab

Use the Professional account. Open `11_full_judging_600.ipynb` in `CSC2508 - Access Control RAG/11.4 - Full judging - 600 pairs`. This self-contained notebook reads Step 10 in place. No script installation or manual answer copy is required.

1. **CPU input check.** Leave both switches off. Section 1 verifies the frozen sample in `10 - Answer generation/600 pairs/inputs` and the separate private `inputs/gold.json` in Step 11.4. Expect 600 pairs.
2. **CPU planning.** After Step 10 finishes and syncs, section 2 verifies the context bundle, generation code version, pair checkpoints, answers and manifest. Missing or inconsistent artifacts stop the notebook. Record the actual number of distinct tasks by metric before reserving compute. The number of Qwen calls is not a judge-call estimate.
3. **Future scoring.** After checking calibration and budget, use one fresh BF16 GPU with at least 34 GiB free. Set CALIBRATION_REVIEWED and RUN_JUDGE to True in section 1, then run sections 1–3. Use one writer. After an interruption rerun with the same inputs. Valid checkpoints are reused. A corrupt checkpoint or oversized prompt stops the run for investigation. Never truncate evidence silently.
4. **CPU review.** After Drive syncs, disconnect the GPU. Start a fresh CPU session with both switches off. Run sections 1–2, set VERIFY_FINISHED to True in section 4 and run that section. Verification compares the saved tables and manifests without loading the model.

## Interpretation

The v2 rubric assesses sufficiency from permitted relevant passages, correctness from those passages and the answer, and grounding from the actual retrieved text and answer. Agreement compares the candidate with the exact-context answer in two orders. Neither reviewer labels nor retrieval settings are sent to Phi-4. Identical grading requests share one checkpoint. Repeated comparisons share the same randomized primary order.

Expect 4,200 rows keyed by sample_id and source. Reference rows have no agreement task. Report the primary order once for the 3,600 strategy comparisons. Use reverse scores for order sensitivity, excluding identical orders. Avoid counting reused decisions or repeated users as independent observations. Human calibration covers only correctness and agreement.

Each private runs subfolder contains numbered checkpoints, judgments.jsonl and meta.json for raw calls, scores.jsonl with task indices, scores.csv for analysis and scores_meta.json for checksums and coverage. Join task indices to judgments.jsonl for reasons and errors. Keep raw and adjusted scores separate. CSV U indicates unscorable correctness, ERROR indicates a failed judgment, and NA indicates no comparison. Inspect invalid responses, order flags, generation flags, refusals and overrides before reporting. Measure exact overlap and relevance recall separately.

## Local reproduction

Use the matching repository and restored checkpoint. Run `python -m src.rag.export_judge_test`, then `python -m src.rag.build_full_judge`. The exporter verifies the seeded assignments, label count and permissions. Keep `data/rag/judge_test_600/gold.json` private and separate from generation. The scripts snapshot is for reproduction within the repository. The notebook pins the evidence hash and the Step 10 notebook version. Run `python -m unittest discover -s tests -v` with mock inference before replacing any snapshot.
