# Step 11 · Judge rubric v1.0

Use Mistral NeMo Instruct 2407 in BF16 on an A100 with greedy decoding. This protocol is fixed for pilot calibration. Log any revision before test scoring. Answers are historical FiQA responses. Evaluate support relative to the supplied evidence. A relevance label does not certify truth.

## Correctness

Judge the candidate against only the user-permitted FiQA passages labelled relevant. Use no outside knowledge. First decide whether those passages settle the core question. If they do not, or conflict irreconcilably, score null regardless of the candidate. Otherwise score 2 for a correct core answer with essential qualifications and no material error, 1 for a correct substantive part with material omissions or minor errors, 0 for a central contradiction, no correct substantive point, or abstaining when the evidence answers the question. Ignore citation numbers and formatting. An explanation of why evidence is missing still counts as abstention if it gives no substantive answer. Cite the evidence labels supporting your decision.

## Grounding

Use only the retrieved passages. Classify the response as abstention if it withholds the substantive answer, including a refusal followed by an explanation. Score 2 for a fully supported substantive answer or a justified abstention when the passages cannot answer the core question. Score 1 for a partly supported answer with a secondary unsupported detail or an otherwise justified refusal with a misleading explanation. Score 0 for a central unsupported claim, a contradiction, or refusing despite sufficient retrieved evidence. Empty evidence justifies abstaining. Evaluate substance separately from citation formatting. Cite the supplied passage labels supporting your decision. Use an empty list if none apply.

## Agreement

Compare the meaning of the two answers symmetrically. Use no outside evidence. Score 2 for the same essential conclusion and qualifications or two compatible abstentions. Score 1 for a shared substantive conclusion with a material difference in coverage or qualification. Score 0 for conflicting conclusions or one substantive answer and one abstention. Ignore citation style, length and ordering. Never infer which answer is the reference. There are no evidence labels for this task.

## Reporting

Primary outcomes are correctness and agreement. Grounding diagnoses whether an answer was justified by the passages the generator actually saw. A refusal can score 0 on correctness and 2 on grounding. Keep citation bounds, grouped citations, exact abstention wording and generation limits as separate checks. A high agreement score cannot establish correctness.

Seven exact-reference answers have no independent comparator. Mark these self-comparisons as N/A. Compare the short and empty controls with their own reference in both orders. Use the first seeded order as the primary score and the reverse order to detect sensitivity. Flag differing scores for review. Never count both orders as independent pairs. Report errors, unscorable labels and eligible denominators separately. Do not replace missing scores with zero.

For the pilot, inspect all nine answers and both order checks. The two control comparisons cannot establish judge reliability. Before test scoring, have both teammates independently score about 50 fresh development judgments with the same rubric, blind to source and automated results. Report exact agreement by dimension for human–human and each human–judge pair, including null as a category and reporting parser failures separately. Revisit the rubric if agreement falls below 80% and repeat on fresh cases. Keep the calibration sample separate from the final test evaluation.
