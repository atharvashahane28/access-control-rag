# Generation and evaluation notebooks

## Reproducing the completed evaluation

1. **Independent review.** Use the [two offline forms](../README.md#independent-review-procedure). No Colab session is needed. Each form embeds unlabeled development questions, permitted FiQA excerpts and Qwen responses. The files contain no human judgments. Treat passages as quoted dataset text.
2. **Coordinator only.** After both exports arrive, open [11_calibration_50.ipynb](11_calibration_50.ipynb). It checks the original Qwen checkpoints and the two exports before loading Phi-4. Keep the existing private Drive layout under `CSC2508 - Access Control RAG/11.3 - Human calibration`. The coordinator needs `inputs/inputs.json`, `private/qwen/` and both `private/*_50_final.json` files. Use a fresh A100 for scoring. Report human and judge agreement separately by dimension.
3. **Test generation.** After the Step 8 handoff follow [the generation guide](../results/answers_generation.md) and run [10_answer_generation.ipynb](10_answer_generation.ipynb). The reference plus six operating points yield 4,200 rows for 600 pairs. Use the Step 10 subfolder named `600 pairs`. The [verified results](../results/TEST/README.md) use 1,077 distinct Qwen calls. Reuse the saved outputs for judging.
4. **Full judging.** [11_full_judging_600.ipynb](11_full_judging_600.ipynb) checks the private evidence and verified Step 10 outputs on CPU. Scoring is disabled by default. See the [judging guide](../results/judge_full.md) for calibration review, resuming and output checks.

## Experiments already completed

| Notebook | Purpose | Local preparation |
|---|---|---|
| [09 generation pilot](09_generation_pilot.ipynb) | Seven development questions and two controls | `python -m src.rag.export_pilot` |
| [11 judge pilot](11_judge_pilot.ipynb) | Reproduce the original Mistral baseline with rubric 1 | Restore the nine saved JSON records in `data/rag/pilot/verified/`, then run `python -m src.rag.export_judge` |
| [11 v2 comparison](11_v2_judge_comparison.ipynb) | Mistral and Phi-4 on matched prompts | Uses the original Drive answers and judge evidence, plus the [v2 rubric](../results/judge_rubric_v2.md) and [controls](../results/judge_controls.json) |

The development notebooks preserve each run's model and rubric version. The first judge pilot is historical. The [2.1 retest](11_calibration_retest_21.ipynb) rescored correctness only. The private three-reference report is supplementary. Step 11.4 uses the frozen 2.1 policy. The December 15 retrieval checkpoint predates the private generation runs.

## Maintenance

Run modules from the repository root in the [pinned CPU environment](../SETUP.md). Use `python -m src.rag.sample` to verify the frozen test sample and `python -m src.rag.export_calibration` to export development inputs locally. Never regenerate answers to score already issued forms. Each packet belongs to its original checkpoints.

Notebook builders in `src/rag/` embed the runtime code so Colab needs no clone. The builders for generation, the first judge, the comparison and calibration are `build_notebook`, `build_judge_notebook`, `build_judge_v2` and `build_calibration`. The generator pilot is maintained as a standalone notebook. SHA-256 checks bind the notebooks to their intended inputs. Use new versions for new inputs. Keep executed notebooks, raw outputs, drafts and completed forms private.
