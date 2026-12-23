# Step 11 v2 · Judge comparison

**Recommendation for human calibration — Phi-4 with the v2 rules.** Use a single judge across strategies. Defer the final choice until fresh blinded calibration. The synthetic totals alone give no raw winner.

Both A100 runs used the same 79 distinct requests. Local replay verified each aggregate table against its manifest, the code and job hashes, control keys, task links and recomputed scores. No GPU rerun. No truncated responses.

| Measure | Mistral NeMo | Phi-4 |
|---|---:|---:|
| Raw control matches across four dimensions | 45/52 | 45/52 |
| Adjusted control matches | 48/52 | 47/52 |
| Distinct gold sufficiency controls | 4/4 | 4/4 |
| Correctness, raw → adjusted | 8 → 11/13 | 9 → 11/13 |
| Grounding, raw and adjusted | 11/13 | 10/13 |
| Agreement, primary control order | 13/13 | 13/13 |
| Raw order reversals across distinct pairs | 3/12 | 0/12 |
| Invalid outputs | 4/79 | 1/79 |
| Inference time excluding model loading | 115.3 s | 144.2 s |

The 52 comparisons reuse four sufficiency decisions across 13 cases. Repeated prompts and scenarios are correlated. All five schema failures came from numeric correctness judgments missing evidence IDs on the real development answers. Scores for the nine real answers lack independent human labels.

Phi-4 preserved both orders of the OANDA refusal comparison. Mistral changed from 1 to 0. Mistral also flipped on the partial and invented-limit controls. Phi-4 nevertheless credited the empty answer with information found only in the gold passage. The rule correctly changed 2 to 0. On the address case Phi-4 identified inadequate gold evidence yet gave the reasonable abstention grounding 0. Mistral got grounding right but treated tax-residence passages as sufficient to answer a legality question.

Both models gave full correctness to an answer omitting settlement time, full support to an invented parking claim, and full grounding to an unnecessary refusal. Include these failure modes in fresh calibration. Check about 50 independent development judgments with two blinded raters, reporting per-dimension agreement, coverage, errors, and overrides. Revisit dimensions below the approximate 80% target. Keep invalid raw outputs visible and avoid using control cases as independent validation.

## Run identifiers

- Phi-4 — `3cb6c006228bff9a8e8af1cd2d45195a164ef4afc1af2f064c9a7cdda59676ff`
- Mistral NeMo — `27659f96b6347b5f5164a736269c043773c61df8bd8a7d15041077e9180cf58d`
