# Step 10 evaluation sample

The sample contains 300 distinct test questions paired with 81 synthetic users. The source workload has 29,839 eligible pairs. Only permissions and workload metadata determine inclusion. Use the same workload IDs for every retrieval configuration and the exact reference.

| Access | In department | Cross department | Mixed | Distinct users |
|---|---:|---:|---:|---:|
| Low | 100 | unavailable | unavailable | 16 |
| Medium | 34 | 33 | 33 | 34 |
| High | 34 | 33 | 33 | 31 |

Mixed means permitted relevant passages occur both inside and outside the home department. Low-access users can only see their home department.

## Procedure

Run `python -m src.rag.sample` with the restored test checkpoint and Python 3.13. The script verifies an existing CSV and refuses to replace a different sample.

1. Read the verified organization workload. Use seed 42 and the quotas in `configs/config.yaml`.
2. Process cells in ascending order of distinct eligible question count, breaking ties by access level and question type in alphabetical order. This gives scarce mixed cells first choice.
3. Draw uniformly without replacement from sorted question IDs still unused across all cells. For each question choose one eligible user uniformly from rows sorted by workload ID. Users may recur.
4. Shuffle the selected pairs with the same random generator and assign consecutive sample IDs starting at zero.

## Interpretation

The design balances access levels for subgroup analysis. Raw averages describe this sample. They do not estimate prevalence across the full workload. Compare strategies within each pair. Compare all three access levels on in-department questions only when holding question type fixed. Questions differ across levels, so access differences may also reflect question difficulty. Account for repeated users when estimating uncertainty.
