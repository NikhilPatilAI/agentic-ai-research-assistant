# Canonical RAGAS run, 24 August 2026 (historical, self-judged)

**Read this first.** In this run one model was both the answer generator and the RAGAS judge:
`opencode/nemotron-3.5-lightning-free`. A model grading its own answers tends to score them high, so these
numbers are a historical record, not a quality claim. A rerun with a separate judge family
replaces them (see the main README once it lands).

## What was measured

* 20 of 20 cases completed: 16 factual retrieval, 4 long context. No unanswerable and no multi-hop cases.
* Local mode: web search off. FAISS `IndexFlatIP` over 50,511 Wikipedia chunks, `all-MiniLM-L6-v2` embeddings.
* RAGAS 0.1.21, one fixed pass, seed 42.
* Recorded `git_dirty: true` at commit `4177689`: the evaluated code had uncommitted changes.

| Metric (n = 20) | Mean | Bootstrap 95% interval |
|---|---:|---:|
| faithfulness | 0.9295 | 0.8395 to 0.9845 |
| answer relevancy | 0.8214 | 0.7639 to 0.8701 |
| context precision | 0.9850 | 0.9617 to 1.0000 |
| context recall | 0.9500 | 0.8500 to 1.0000 |

Source: [`e2e_rag_local_20260824T080419Z_summary.json`](e2e_rag_local_20260824T080419Z_summary.json).

## How the 20 cases were assembled

The harness checkpoints every scored case and, with `--resume`, reuses a case only when its
configuration fingerprint matches. The final run therefore stitched together cases scored in
six processes on 24 August between 05:46 and 08:04 UTC:

| Cases | Scored in |
|---|---|
| wiki-001, wiki-002 | `e2e_rag_local_20260824T054657Z_*` (this folder) |
| wiki-003, wiki-004 | `e2e_rag_local_20260824T080419Z_*` (the final run itself) |
| wiki-005 to wiki-008 | `shards/local_05_08/` |
| wiki-009 to wiki-012 | `shards/local_09_12/` |
| wiki-013 to wiki-016 | `shards/local_13_16/` |
| wiki-017 to wiki-020 | `shards/local_17_20/` |

Each row above is byte-for-byte the same answer and score as the matching row in the final
cases file (checked on 2026-12-01).

Absolute local paths in recorded commands were made repo-relative on 2026-12-01; see
[`../archive/redaction_log.json`](../archive/redaction_log.json).
