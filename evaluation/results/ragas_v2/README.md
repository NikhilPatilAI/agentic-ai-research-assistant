# RAGAS ablation, 2026-12-02 (Azure AI Foundry)

* Dataset: `evaluation/e2e_rag_dataset_v2.json` (frozen; 16 factual, 12 multi-hop, 4 long-context,
  12 unanswerable).
* Generator: `gpt-6-sol` (reasoning effort `none`) for every pipeline role. Web search off.
* Judge: `DeepSeek-V4.1-Flash-1017`, RAGAS 0.4.4. Refusals are classified by the judge
  (ANSWERED or DECLINED); the earlier text-pattern call is kept as `refused_pattern`.
* A = August linear pipeline, dense retrieval. B = agentic graph, dense. C = agentic graph,
  hybrid BM25 + dense with MiniLM reranking over 20.
* A and B were scored on faithfulness, context recall and answer correctness; C on all five
  metrics. The judge saw every context the generator saw (A always had 5, B and C up to 8).
* Combined table: `ablation_summary_20261202T114838Z.json`; method and reading in
  `docs/evaluation.md`.
