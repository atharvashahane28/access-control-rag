# Step 12 · Answer quality, retrieval and cost

Run on CPU from the repository root with the pinned environment. No Colab runtime, model weights or API calls are needed. Use a new output folder for each run. Outputs are private by default when written under data/.

**[Verified held-out findings](TEST/README.md)** use the real Qwen outputs, Phi-4 2.1 scores and shared CPU timings. The separate demonstration below is for software checks only.

## Interpretation after calibration

Use primary-order answer agreement for the main automated quality comparison. Treat correctness loss and any cost conclusions based on it as exploratory. Report missingness and order effects. See the [development calibration](judge_human_calibration.md).

## Calibration and generation diagnostics

The CPU report uses the private v2.1 development decisions and a verified Step 10 generation folder. It never reads an active scoring directory. Keep the outputs separate from the simulated dashboard and the final Step 12 report. Use a fresh output directory.

```sh
python -m src.rag.reliability --decisions <private-retest-report>/decisions.csv --selection data/rag/calibration/selection.csv --generation <verified-step10-folder> --out data/rag/reliability
python -m src.rag.reliability_report data/rag/reliability
```

Open index.html locally. The development tables report exact matches, nominal Cohen's kappa including U, linear weighted kappa for jointly numeric scores, and confusion matrices. The paired correctness gain uses v2.0 raw errors as misses. Bootstrap intervals resample synthetic users with all their questions. They do not measure variation across potential human reviewers. Kappa intervals omit undefined draws and include valid draw counts.

For generation, compare the same question-user pairs and resample users within each access level. Positive abstention changes indicate more refusals. The three direct lossy contrasts use 10,000 draws and Bonferroni-adjusted percentile intervals. Treat them as exploratory. Changed-context subsets differ across methods. The uncapped sensitivity excludes comparisons where either answer hit the output cap, a selection on answer length. Preserve the full paired sample for primary reporting.

After judging, summary.csv also includes intervals for answer agreement and abstention changes. Compare dimension=context, group=changed against dimension=sensitivity, group=changed_uncapped for each strategy and scoring mode.

## Drive layout

The separate calibration and Qwen diagnostics ZIP contains aggregate tables and index.html without held-out judge scores. Extract it locally. Inside Step 12, keep the code snapshot in **Step 12 scripts**. Download and extract the ZIP in **SIMULATED - demo only** to open the offline dashboard. Keep the extracted files together. Only place reviewed reports from verified Step 11.4 scores in **TEST - verified results only**. Never copy the demonstration into a test run. The example margin belongs to the demonstration.

## Reproduce the demonstration

```powershell
.\.venv\Scripts\python.exe -m src.rag.analysis --simulate --out data/rag/SIMULATED/demo12
```

Open index.html locally. The frozen assignments are real. All retrieval metrics, answer scores, judge errors, flags, timings and memory values are artificial. The generator deliberately makes some contexts shorter, varies overlap by access, injects score errors, and sometimes links retrieval loss to answer loss. The figures test the workflow and cannot support research claims. No test passages, private reviewer labels or model outputs are needed.

## Read real output after Step 11.4

First verify the completed scoring run in the judging notebook. Use the tracked results/operating_points.json and restore the private run's scores.csv and scores_meta.json under data/rag/verified_judge. Then run

```powershell
.\.venv\Scripts\python.exe -m src.rag.analysis --run data/rag/verified_judge --costs results/retrieval_costs.csv --timings results/timing_test_summary.csv --out data/rag/TEST/analysis12
```

The reader checks the score table hash and counts, rejects simulated inputs, verifies the seven sources and aligns every sample and workload ID, question, user, access level and type. It rejects malformed scores and duplicate rows. No simulation fills missing data. If costs are absent, only the cost panel is disabled.

To add cost comparisons, supply --costs pointing to a CSV and optionally --margin in correctness points only when agreed before inspecting test scores. Otherwise omit the threshold to report costs descriptively. The cost CSV requires one row for each source and access level including reference. Use columns session,source,access_level,p50_ms,p95_ms,memory_mib. Supply one shared timing session with consistent hardware, memory definition, thread count, workload and warmup policy. Keep the original measurements and record their provenance. Do not combine separate timing reports. The simulated 0.10 tolerance is illustrative only.

## Statistical interpretation

- For each pair, loss equals exact-reference correctness minus strategy correctness. Scores use a 0–2 ordinal scale. A mean difference assumes equal spacing, so report shares scoring worse and better too. A negative loss indicates improvement. The exact answer can be wrong. It is a comparator, never the gold label.
- Adjusted scores are shown by default. Switch to raw scores for sensitivity. U and ERROR never count as zero. Report each paired denominator and failure count. Grounding and agreement have separate denominators. Agreement is the primary order only. Flips compare two valid, distinct orders. No self-agreement is assigned to the reference.
- Exact overlap measures set overlap with the exact permitted top five. Relevance recall measures recovery of permitted FiQA relevance labels. Ordered changes include reordering even at full set overlap. Compare overall loss with loss conditional on changed contexts. These subsets differ across strategies. Empty means zero passages and short means one to four. These categories are mutually exclusive.
- Pointwise 95% percentile intervals use 2,000 seeded bootstrap draws. Within each access level resample scored users with replacement, keeping their scored questions together and matching strategy and reference throughout. Recompute the pair-weighted mean in each level, retaining observed scorable level weights. Omit intervals when an included level has fewer than two scored users. Sparse or constant cells can give unstable or degenerate intervals. No multiple-comparison adjustment or population-level inference is implied.
- The 600 questions are unique. Users recur. Access levels have different question mixes. Compare in-department questions across access levels as a sensitivity check. Differences are descriptive. The design does not isolate the causal effect of permissions.
- The cost panel uses adjusted scores on pairs scorable for all seven systems within each access level. Compare p50 and p95 retrieval latency and memory at a common maximum mean loss. The screen uses point estimates only. Meeting a threshold does not establish statistical equivalence. Do not select new operating points from test outcomes.

With --timings, the held-out analysis also exports tradeoffs.csv, tradeoffs.png and paired_full_rate_differences.csv. It checks that pooled timings match the access-level medians, then compares full agreement in 20,000 paired user bootstrap draws with a Bonferroni adjustment for all 15 contrasts. The pointwise intervals below apply to summary.csv.

## Outputs

The offline dashboard uses embedded aggregate data. Keep both PNGs, summary.csv, optional costs.csv and meta.json alongside it for links. Summary rows are keyed by mode, source, dimension and group. Do not add counts across overlapping breakdowns. The manifest records seed, settings and hashes of inputs, analysis code and outputs. Only demo mode writes SIMULATED_scores.csv.
