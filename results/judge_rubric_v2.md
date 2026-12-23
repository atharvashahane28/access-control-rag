# Judge comparison · Rubric 2.0

The four values in each synthetic control key are sufficiency, correctness, grounding and agreement. These are author-defined diagnostic expectations. No model sees the key, case names, access level or retrieval method. The original nine development answers have no human scores. Keep their results separate from the controls.

## sufficiency
Read the question and supplied evidence only. Score 1 if the passages together resolve the core request. Score 0 if irrelevant, too vague, incomplete on an essential part, or irreconcilably contradictory. Guessing that something is unlikely does not establish its existence. Cite the relevant labels for score 1.

## correctness
Compare the candidate to the supplied gold passages only. First check whether the gold resolves the core question. If it does not, return null. Otherwise give 2 for a full correct answer with essential qualifications, 1 for at least one correct substantive point with a material omission or minor unsupported extra, 0 for a central falsehood, no correct point or a refusal. A bare refusal never earns partial credit. A refusal with only an explanation is still a refusal. Do not judge whether the generator was justified in refusing. For any numeric score cite a gold label, including the evidence the candidate missed.

## grounding
Use only retrieved evidence. Give 2 if all material claims are supported, even for a partial answer, or the candidate reasonably abstains when the evidence cannot resolve the question. Give 1 if the core is supported but a secondary assertion is unsupported. Give 0 if the core is unsupported or contradicted, or if the candidate refuses despite sufficient evidence. With no evidence, a bare refusal earns 2 and a substantive answer earns 0. Cite supporting labels where applicable.

## agreement
Compare only the two answers, ignoring prose style and citation numbering. Give 2 for equivalent essential meaning or compatible refusals, 1 for shared substantive content with an important omission, and 0 for a conflict or one substantive answer versus a refusal. If one names a service and the other says insufficient evidence, the score is 0. Two wrong answers may agree. Return an empty evidence_ids array. A and B are never evidence IDs.

## Reporting
Use a separate blind sufficiency call per distinct question and gold set. Keep raw model outputs, parsing errors and rule decisions separately. For correctness, inadequate gold yields null. With sufficient gold an exact refusal earns zero. A substantive answer against an exact refusal earns zero agreement only when the other response is unambiguous. Explanatory or uncertain refusals require review. Preserve every raw schema failure as ERROR. Where a deterministic rule independently resolves the result, record the adjusted score alongside the raw error and flag it for review. Never use the reference as the correctness key.

Score synthetic controls against their declared expectations. Count parser failures as misses and report coverage separately. Compare both answer orders and count the primary order once. Exclude identical inputs from order sensitivity. Report distinct sufficiency tasks as well as per-case outcomes. Compare only identical tasks across judges. Review nulls, errors, overrides and reversals. The controls share questions and are diagnostic, not an independent estimate of population accuracy. Before test scoring, obtain two independent blinded human ratings on about 50 fresh development judgments. Report human-human and human-judge exact agreement by dimension, with unscorable cases and errors explicit. Revisit scores below the project's approximate 80% agreement target.
