# Step 11 · First judge pilot review

Run `5ccaee13799e1b285d6316c9b85aa5dc81db6537b96dad05eccb3a07acf030d4` used rubric 1.0 and Mistral NeMo Instruct 2407 on an A100 40 GB. All 22 checkpoints, the JSONL table and manifest matched their Drive SHA-256 hashes. Local read-only replay verified the run against the original nine records, evaluator and rubric. Generation time summed to 42.0 seconds excluding model load.

**Decision recommendation** — Hold full scoring until recalibration. These are development diagnostics. They provide no estimate of human agreement or test accuracy.

| Case | Correctness | Grounding | Agreement, primary / reversed |
|---|---|---|---|
| 1095 credit inquiries | 1 | 2 | — |
| 17026 LinkedIn | Error | 2 | — |
| 18780 reference | 2 | 2 | — |
| 18780 short | 2 | 2 | 2 / 2 |
| 18780 empty | Error | 2 | Error / 2 |
| 20768 renting an address | Error | 2 | — |
| 374 Trending 25 | 1 | 2 | — |
| 4081 stock options | 2 | 2 | — |
| 4702 NYSE calendar | 2 | 2 | — |

Scores above reproduce the validated output. Errors have no usable score. Dashes indicate excluded self-comparisons. No original records were edited.

## Review findings

- 18 of 22 calls passed structural validation. Three numeric correctness scores omitted all supporting labels. One agreement call cited A as evidence. All four returned JSON, but violated the response contract.
- For the empty control, the permitted labelled passage answers the question. The refusal merits correctness 0 and grounding 2. The raw correctness response proposed 2. The reference names OANDA and the control abstains, so agreement should be 0 in both orders. The raw primary response proposed 1 and the reverse scored 2. One failed validation, so this is not a valid pair for estimating order effects.
- The two literal refusals for 1095 and 374 received partial credit without a correct substantive point. For 1095 the evidence discusses soft and hard inquiries, suggesting 0 if judged sufficient. For 374 a comment on practicality does not establish whether the named product exists. Null is more defensible there. The LinkedIn and address labels also appear insufficient for the specific questions and need human review.
- Grounding scored 2 across all nine cases. The pilot has no deliberate unsupported-answer negative control. A ceiling result alone cannot demonstrate discrimination.

## Before scaling

Separate evidence sufficiency from candidate scoring. Require the judge to decide sufficiency without seeing the candidate. Map insufficient labels to null and exact abstentions on answerable questions to 0. Keep explanatory refusals available for substantive review. Enforce the agreement rule when only one answer is an unambiguous refusal. Retain unconstrained model outputs for comparison. Test new controls including an unsupported claim, a partial answer, a contradiction and paraphrases. Report structural errors independently. Calibrate on fresh development cases with two independent raters before test scoring.
