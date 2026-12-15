# Project timeline

Updated November 29, 2026. **Paused after the completed post-filtering retrieval milestone.** Resume with per-role HNSW indexes.

## Milestones

| Milestone | Status | Outcome / remaining work |
|---|---|---|
| FiQA preparation and embeddings | Complete, reproduced Nov 16 | 57,600 passage and 648 test-question vectors; unrestricted baseline reproduced on the RTX 2070 |
| Synthetic organization | Complete, Nov 16 | 20 departments, 60 roles, 100 users; 29,839 eligible test pairs |
| Exact permitted reference | Complete, Nov 16 | Top 5 for every eligible pair; zero unauthorized passages |
| HNSW post-filtering | Complete, Nov 29 | Nine configurations evaluated on development and test; selection frozen using development only |
| Per-role HNSW indexes | **Next** | Search role indexes, merge/deduplicate multi-role results, measure memory duplication |
| In-search filtering | Planned | Verify FAISS traversal semantics, then implement and evaluate |
| Three-strategy comparison | Partially complete | Shared workloads, references, and timing protocol exist; remaining strategies still needed |
| RAG generation and judging | Not started | Fixed generator/prompt, separate judge, about 300 questions, about 50 manually checked judgments |
| Analysis and final report | Pending | Compare answer quality, retrieval quality, latency, memory, and affected user groups |
| HoneyBee / answer-aware tuning | Optional stretch | Only after the required comparisons |

## Latest experiment: what was tested

The shared HNSW index contains the full **57,600-passage corpus**; each exact reference searches only that user's permitted subset. Quality evaluation covers all **500 development questions / 23,062 eligible pairs** and all **648 test questions / 29,839 eligible pairs**, for each of nine configurations. The same question can be tested for multiple users because permissions differ.

Only performance measurements are sampled: **700 pairs per split**, one warm-up and three measured repetitions, one CPU thread. Candidate counts of 5, 25, 100, or 500 control the retrieved pool before filtering; they do not shrink the corpus.

Development selected **k'=500, efSearch=512**, the only configuration meeting 0.95 mean exact-neighbor overlap in every access level. Its minimum development overlap was 0.9782. Test results did not change the selection.

| Test access level | Exact-neighbor overlap | Short results | Post-filter p50 | Matched exact p50 |
|---|---:|---:|---:|---:|
| Low | 98.42% | 2.4% | 3.789 ms | 0.973 ms |
| Medium | 99.76% | 0.4% | 3.816 ms | 4.935 ms |
| High | 99.999% | 0% | 3.801 ms | 20.009 ms |

At this selected setting, exact search was faster for low-access users, while HNSW was faster for high-access users. Smaller candidate pools lost more permitted neighbors, especially for low-access users. **We have not yet measured whether these retrieval losses affect generated answers.**

Validation: **22 tests passed**, plus independent audits of **476,109 configuration-pair outputs**, **42** brute-force reference cases, and **378** fresh candidate-filter cases. Zero unauthorized passages were returned. Original passage/test embeddings, organization, and test reference remained unchanged under SHA-256 verification.

Details: [development report](results/postfilter_dev.md), [test report and plots](results/postfilter_test.md), and [audit summary](results/postfilter_audit.json). Timing is warm, sequential, and machine-specific; repeated users/questions are correlated. Serialized index size (183.7 MiB) is not process RAM. No answer-quality or statistical-significance claims are made.

## Resume here

1. **Per-role indexes:** reuse the fixed organization, development/test workloads, exact references, and timing samples. Merge/deduplicate multi-role results; measure memory amplification from overlapping roles.
2. **In-search filtering:** verify what FAISS permits during graph traversal before naming or implementing the strategy.
3. **Compare all three strategies:** tune on development only; retain separate exact-neighbor overlap and permitted-label recall, shortages, authorization checks, and access-level/category breakdowns. Keep the current post-filtering selection fixed for comparisons.
4. **Add the LLM experiment:** choose generator and separate judge, freeze prompts, define sampling of about 300 questions/user pairs, and manually check about 50 judgments.
5. **Write the final analysis:** connect retrieval losses to answer quality and cost. Pursue stretch goals only if time remains.

Code, tests, configuration, documentation, and small result reports/plots belong in Git. Dataset files, embeddings, indexes, raw outputs, caches, `data.zip`, and local environments remain excluded. For another computer, follow [SETUP.md](SETUP.md); full pipeline commands and artifact locations are in [README.md](README.md).
