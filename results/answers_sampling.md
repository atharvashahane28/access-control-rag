# Step 10 evaluation sample

The sample contains 600 distinct test questions paired with 93 synthetic users. The source workload has 29,839 eligible pairs. Only permissions and workload metadata determine inclusion. Use the same workload IDs for every retrieval configuration and the exact reference.

| Access | In department | Cross department | Mixed | Distinct users |
|---|---:|---:|---:|---:|
| Low | 200 | unavailable | unavailable | 17 |
| Medium | 67 | 67 | 66 | 38 |
| High | 67 | 67 | 66 | 38 |

Mixed means permitted relevant passages occur both inside and outside the home department. Low-access users can only see their home department.

## Why expand the sample?

The retrieval team reported that lossy in-search changed passages for only 30 of the original 300 pairs. We expanded the sample after reviewing retrieval differences and before generating test answers. The extension uses no pair-level retrieval outcomes. Estimate the actual number of distinct prompts from the final context export. Cache hits reduce inference work while retaining all 4,200 comparison rows.

## Procedure

Run `python -m src.rag.sample` with the restored test checkpoint and Python 3.13. The script verifies an existing CSV and refuses to replace a different sample.

1. Read the verified organization workload. Use seed 42 and the quotas in `configs/config.yaml`.
2. Process cells in ascending order of distinct eligible question count, breaking ties by access level and question type in alphabetical order. This gives scarce mixed cells first choice.
3. Draw uniformly without replacement from sorted question IDs still unused across all cells. For each question choose one eligible user uniformly from rows sorted by workload ID. Users may recur.
4. Reproduce the original draw using original_quotas and verify it against [the archived CSV](answer_sample_300.csv). Keep IDs 0–299 and their row order.
5. Remove all rows for those 300 questions and repeat the draw with seed 42 for the remaining quotas. Add 100 low-access pairs and 33 in-department, 34 cross-department and 33 mixed pairs at each of medium and high access. Shuffle only this second batch and append it as IDs 300–599. The active [answer_sample.csv](answer_sample.csv) contains both batches.

## Interpretation

The design balances access levels for subgroup analysis. Raw averages describe this sample. They do not estimate prevalence across the full workload. Compare strategies within each pair. Compare all three access levels on in-department questions only when holding question type fixed. Questions differ across levels, so access differences may also reflect question difficulty. Account for repeated users when estimating uncertainty.
