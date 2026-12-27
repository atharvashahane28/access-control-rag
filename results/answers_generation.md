# Step 10 · Generate answers

## Before using a GPU

The Drive folder `CSC2508 - Access Control RAG/10 - Answer generation/600 pairs` holds the self-contained Colab notebook, an inputs folder, a scripts snapshot and a runs folder. The original 300-pair CSV remains in the parent Step 10 inputs folder. The earlier notebook and scripts are in the project archive. Use only the notebook and inputs under the new subfolder for the expanded sample. Use the repository for local exports.

1. Complete the joint Step 8 review and obtain `results/operating_points.json` and its six saved test arrays with their manifests. Keep the relative paths specified in the handoff. The December 15 checkpoint includes only the post-filtering strategy. Do not regenerate shared retrieval results.
2. From the repository root run `python -m src.rag.export_full` in the pinned environment. It checks the sample against the seeded draw, verifies the exact reference and the test arrays, checks each passage against the user's permission mask, then writes `data/rag/full_600/contexts.json` and `contexts.sha256`. Both stay outside Git. If a handoff path or naming convention changes, review the contract with Track R before adjusting the exporter.
3. Place both context files beside `answer_sample.csv` in the Step 10 inputs folder. Run notebook sections 1 and 2 on CPU. Expect 600 pairs and 4,200 rows. Record the exact number of model calls and the number of ordered passage lists differing from the reference per strategy. These counts require all six retrieval outputs. A missing-context stop is expected before handoff. The call count depends on matching contexts.
4. Run sections 1–4 in a fresh A100 runtime. Keep one session writing at a time. Allow Drive to sync, disconnect the GPU, then run sections 1, 2 and 5 on CPU. Rerun sections 1–4 after interruption. Completed pairs are verified and skipped. A damaged checkpoint triggers an error. Preserve it for investigation.

## Reading the outputs

Each run directory is identified by bundle and code hashes. It contains one checkpoint per sample ID, `answers.jsonl` and a final `meta.json` with hashes and settings. Records contain the original sample metadata, source, ordered IDs, prompt with passage text, unmodified generated text, validation flags and generation metadata. Join source names to the operating points in the manifest. A non-null `reused_from` points to the first identical context for the same pair. Count generation seconds and tokens only once, on rows with a null `reused_from`.

Generation uses the pilot model revision and decoding policy. No gold labels, strategy name or access level are supplied to the generator. Citation checks flag formatting and bounds. Assess support separately.

## Maintenance

After changing the runner, validator, sample or settings, run `python -m src.rag.build_notebook` and `python -m unittest discover -s tests -v`. Publish a new version without overwriting executed notebooks. Keep the inputs and outputs for each run together.
