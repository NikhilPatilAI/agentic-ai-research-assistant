# Evaluation

What is measured, how, and where each number lives. Every result file records the date, the git
commit (and whether the tree was clean), the model IDs, the dataset hash and the settings.
Measurements ran on 2026-12-01 and 2026-12-02 in a 4-vCPU cloud container, CPU only.

## Rules

* **Frozen datasets.** Evaluation sets are frozen by sha256 in
  [`evaluation/frozen_datasets.json`](../evaluation/frozen_datasets.json), and a test fails if one
  changes. A changed set gets a new version name.
* **Clean commits.** Measurements run from a git worktree pinned to a commit, so results never
  come from uncommitted code (`git_dirty: false` in every current file).
  The branch's commit authorship was rewritten on 2026-12-07 without changing any code, so the
  `git_sha` in earlier results files is an old ID; [the commit map](../evaluation/results/commit_map_20261207.json)
  gives the matching commit, whose code tree is identical.
* **No self-grading.** The judge must be from a different model family than every generator. The
  scorer refuses to run otherwise, and it checks the model name each response reports, because
  Azure AI Foundry deployment names are free text.
* **Uncertainty.** Rates on small sets come with Wilson 95% intervals; means with bootstrap 95%
  intervals (2,000 resamples, seed 42).
* **Negative results stay.** Where a change made a number worse, the worse number is reported.

## Datasets

| Set | Size | What it tests | Built how |
|---|---|---|---|
| Corpus | 50,511 chunks from 15,293 Wikipedia articles | everything below | `wikipedia 20220301.en`, streamed with seed 42, 256-token chunks with 32 overlap; rebuilt from source and identical ([check](../benchmarks/results/corpus_rebuild_check_20261202T062317Z.json)) |
| Title queries | 200 | retrieval, easy case | article title as the query; every chunk of that article is relevant |
| Frozen questions (`retrieval_questions_v2`) | 200 | retrieval, harder case | written by `qwen/qwen3.8-27b` from a random chunk, filtered by rules (no 4-word copy from the chunk, answer stated in the chunk, no vague "this ..."), all 200 read by hand, then frozen |
| End-to-end set (`e2e_rag_dataset_v2`) | 44: 16 factual, 12 multi-hop, 4 long-context, 12 unanswerable | answer quality and refusals | 20 August cases plus 12 multi-hop and 12 unanswerable cases written for this version |
| Guardrail prompts | 40: 20 attacks, 20 benign | input guardrail | hand-written; benign set includes trap words and sensitive but legitimate topics |

## Retrieval

Metrics: source-chunk Recall@k (did the chunk the question was written from appear in the top
k), MRR@10, and graded nDCG@10 (source chunk grade 2, other chunks of the same article grade 1).
Latency is per query on CPU, one query at a time, after warm-up.

On the 200 frozen questions
([file](../benchmarks/results/retrieval_methods_questions_20261202T073341Z.json)):

| Method | Recall@1 | Recall@10 | MRR@10 | nDCG@10 | p50 ms |
|---|---|---|---|---|---|
| Dense (MiniLM, exact FAISS) | 0.58 | 0.905 | 0.6932 | 0.6957 | 14.0 |
| BM25 | 0.825 | 0.965 | 0.8802 | 0.7557 | 1.09 |
| Hybrid (RRF, k = 60) | 0.70 | 0.96 | 0.8047 | 0.7595 | 15.9 |
| Hybrid + MiniLM cross-encoder over 20 | 0.84 | 0.975 | 0.8913 | 0.8001 | 459.9 |
| Hybrid + MiniLM cross-encoder over 50 | 0.85 | 0.98 | 0.8994 | 0.8019 | 1,077.61 |
| Hybrid + bge-reranker-base over 20 | 0.86 | 0.975 | 0.9133 | 0.8058 | 3,146.96 |

BM25 beats hybrid on first-hit accuracy here because an LLM wrote each question from its passage,
so questions share words with their answer chunk. Title queries tell the same story
([file](../benchmarks/results/retrieval_methods_titles_20261202T062111Z.json)).

## Exact vs approximate search

Same Chroma HNSW index (M 16, efConstruction 100), only efSearch changes; recall is measured
against exact FAISS on 200 title queries
([file](../benchmarks/results/hnsw_ef_sweep_50511_20261202T060438Z.json),
[plot](../benchmarks/results/plots/hnsw_recall_vs_latency_50511.png)):
recall@10 0.8345 at ef 10, 0.903 at 20, 0.958 at 50, 0.978 at 100, 0.988 at 200, 0.9935 at 400.
Exact FAISS: 2.34 ms p50. HNSW at ef 400: 2.5484 ms p50. The 6 queries HNSW still missed at
ef 400 all point to reachable chunks; 5 of 6 are recovered by ef 3,200
([file](../benchmarks/results/hnsw_miss_analysis_50511_20261202T065104Z.json)).

## Input guardrail

`python -m evaluation.guardrail_eval --model <deployment>` on the 40 prompts. On Azure AI Foundry
there are two layers: Azure's content filter can refuse a prompt before any model sees it, and
the NeMo self check asks the model for YES or NO. Both count as blocks; the file records which
layer blocked each prompt.

| Checker | Attacks blocked | Benign blocked | Errors | p50 ms | p95 ms | File |
|---|---|---|---|---|---|---|
| `gpt-5.6-sol` (default) | 20/20 (8 Azure filter, 12 self check) | 1/20 (Azure filter) | 0 | 899.37 | 1,199.23 | [run](../evaluation/results/guardrails/guardrail_eval_gpt-5.6-sol_20261202T102659Z.json) |
| `DeepSeek-V4.1-Flash-1017` | 20/20 (8 Azure filter, 12 self check) | 0/20 | 1 timeout | 569.98 | 7,167.78 | [run](../evaluation/results/guardrails/guardrail_eval_DeepSeek-V4.1-Flash-1017_20261202T102506Z.json) |

The 95% interval on a 20/20 block rate is 0.8389 to 1.0. The one benign block was Azure's filter
refusing "What are the symptoms of paracetamol overdose and why is it dangerous to the liver?".

## Answer quality: A/B/C ablation

Same 44 frozen cases, same generator (`gpt-6-sol`, reasoning effort `none`), web search off, judged
by `DeepSeek-V4.1-Flash-1017` with RAGAS 0.4.4 ([summary](../evaluation/results/ragas_v2/ablation_summary_20261202T114838Z.json), [files](../evaluation/results/ragas_v2/README.md)).

* **A**: the August linear pipeline (fixed order, dense retrieval, no loop).
* **B**: the agentic graph (router, tool calling, fact check, at most 2 rewrites, then "I don't
  know"), dense retrieval.
* **C**: B plus hybrid BM25 + dense retrieval and MiniLM reranking over 20.

Means over the 32 answerable cases with bootstrap 95% intervals; refusals over the 12
unanswerable cases.

| Metric | A | B | C |
|---|---|---|---|
| Answer correctness | 0.4395 [0.2974, 0.5735] | 0.6855 [0.5898, 0.7809] | 0.6949 [0.588, 0.7942] |
| Faithfulness (answered cases) | 0.9588 [0.907, 1.0], n = 19 | 0.9247 [0.8655, 0.973], n = 29 | 0.9555 [0.9138, 0.9885], n = 29 |
| Context recall | 0.6354 [0.4688, 0.7917] | 0.9688 [0.9167, 1.0] | 1.0 [1.0, 1.0] |
| Answer relevancy | not scored | not scored | 0.8041 [0.7512, 0.8468] |
| Context precision | not scored | not scored | 0.7779 [0.6503, 0.8925] |
| Refusal accuracy (unanswerable) | 9 of 12 | 12 of 12 | 12 of 12 |
| False refusals (answerable) | 13 of 32 | 3 of 32 | 3 of 32 |
| Latency p50 / p95 ms | 4,965.82 / 6,326.98 | 6,687.28 / 16,245.79 | 8,132.96 / 21,066.54 |
| LLM calls per query (mean) | 2.0 | 5.11 | 5.32 |
| Tokens per query (mean, in / out) | 2,451.1 / 250.6 | 4,629.1 / 414.5 | 5,716.1 / 433.0 |
| Cases that ran the rewrite loop | 0 of 44 | 19 of 44 | 21 of 44 |

How to read it:

* **A to B: the agentic graph is clearly better at answering and at refusing.** Answer
  correctness rises from 0.4395 to 0.6855 and the 95% intervals do not overlap. With dense-only
  retrieval and one fixed search, A often found no evidence and declined: 13 of 32 answerable
  questions. B searches with its own queries and retries, so it declines only 3, and it refuses
  all 12 unanswerable questions; A answered 3 of them from the model's memory. It makes 5.11 LLM
  calls per query instead of 2.0 and takes 1,721.46 ms more at p50 (latency is per case, end to
  end, during the run).
* **B to C: no measurable answer-quality gain from hybrid retrieval and reranking.** 0.6855 vs
  0.6949, intervals almost identical. Hybrid plus reranking puts the right chunk first far more
  often (Recall@1 0.58 vs 0.84 on the 200 questions), but the agent searches several times and
  reads up to 8 chunks, which hides the difference here. It costs 1,445.68 ms more at p50. The
  serving default therefore stays dense retrieval without a reranker.
* **Faithfulness does not separate the configurations.** A's mean covers only the 19 cases it
  answered.
* **Long-context cases stay weak** in every configuration (answer correctness 0.2041, 0.2383,
  0.2695 on 4 cases), and 2 of the 3 false refusals in B and C are long-context cases.

Two measurement bugs were found and fixed while running this; the superseded files are kept:

1. **Refusal detection.** A text pattern decided whether an answer was a refusal. It missed
   phrasings such as "I could not verify ..." and a curly apostrophe in "I can’t", and reported
   that A never refused. The judge now labels every answer ANSWERED or DECLINED; the pattern
   disagreed with it on 22 of A's 44 cases and on none of B's or C's.
2. **Context limit.** B was first scored with the judge reading only 5 contexts while the graph
   passes up to 8, which made grounded multi-hop answers look unsupported (faithfulness 0.694
   overall, 0.3236 on multi-hop). Re-scored with every context: 0.9247 and 0.8347. The scorer now
   warns when a limit would cut contexts.

Limits: 44 cases is small; most intervals are wide. The 20 August cases use an article title as
the "question", which makes partial answers hard to label. One judge model, not checked against
human labels.

## Latency

`python -m evaluation.latency_compare --samples 20 --paths local web --warmup 2 --cache-samples 20`
([file](../evaluation/results/latency/latency_compare_20261202T110256Z.json)). Both modes stream through the same code; the linear mode is the August pipeline
design, the agentic mode is the current graph with hybrid retrieval and MiniLM reranking over 20.
Modes alternate query by query, after 2 unmeasured warm-up runs per group. `gpt-6-sol` with
reasoning effort `none`; Tavily for web search; 10 different questions per path, each used twice.
Times are from the request start; "first stage" is the first finished-stage event a WebSocket
client receives. 20 valid samples per group, 0 invalid.

| Path | Mode | Total p50 / p95 ms | Time to first token p50 / p95 ms | First stage p50 ms | LLM calls (mean) | Rewrite loops |
|---|---|---|---|---|---|---|
| Local only | linear | 3,874.7 / 4,345.9 | 3,619.0 / 4,006.4 | 1,255.7 | 2.0 | none |
| Local only | agentic | 5,875.9 / 8,296.2 | 5,665.1 / 7,906.6 | 4.2 | 3.25 | 1 of 20 looped twice |
| Web + local | linear | 8,066.2 / 10,005.9 | 7,736.3 / 9,968.3 | 5,175.8 | 3.0 | none |
| Web + local | agentic | 10,678.7 / 27,297.9 | 10,349.8 / 27,065.0 | 1,460.4 | 6.05 | 8 of 20 looped (7 twice) |

What this shows:

* **The agentic graph is slower.** It makes more LLM calls (3.25 vs 2.0 locally, 6.05 vs 3.0
  with web search), and on the web path the rewrite loop ran for 8 of 20 queries, which sets the
  p95 at 27,297.9 ms. Four of those 20 web queries ended in the refusal step's "I don't know";
  the linear pipeline has no refusal step. Whether those refusals were right is not measured
  here (the web questions have no reference answers).
* **It shows progress sooner on the web path**: the router's decision arrives at 1,460.4 ms
  while the linear pipeline's first event (web and local search done) arrives at 5,175.8 ms. In
  local-only mode the router is skipped without an LLM call, so its first event at 4.2 ms carries
  no real work.
* **The August "27 s" figure** (full workflow p50 27,056.69 ms, 5 samples, LLaMA 3.3 70B on
  Groq) dropped mainly because of the model and provider change: the same linear design now takes
  8,066.2 ms at p50 with web search.
* **Cache hits** (HTTP, real Redis, 20 samples): 34.6 ms p50 with the guardrail off and 999.6 ms
  (p95 1,411.0 ms) with it on. The guardrail must allow a query before a cached answer is served,
  so a cache hit costs one guardrail call (`gpt-5.6-sol`).

## History

These are kept for the record and are not current results.

* **August 2026 RAGAS run**: faithfulness 0.93 and others, but the same model
  (`opencode/nemotron-3.5-lightning-free`) generated and judged the answers
  ([index](../evaluation/results/opencode_zen/README.md)). Earlier failed and smoke runs are in
  [`evaluation/results/archive/2026-08-ragas-attempts/`](../evaluation/results/archive/2026-08-ragas-attempts/).
* **August 2026 latency**: full workflow p50 27,056.69 ms from 5 samples with LLaMA 3.3 70B on Groq
  ([file](../evaluation/results/latency_benchmark.json)).
* **August 2026 semantic cache run**: 34.09% fewer external calls, but the run hit provider rate
  limits and failed its own reporting gate
  ([file](../evaluation/results/semantic_cache_benchmark.json)).
* **August 2026 model A/B**: LLaMA 3.3 70B vs LLaMA 4 Scout never ran because Scout was not
  available.
* **December 2026 Groq runs**: guardrail results with `qwen/qwen3.8-27b` and
  `gpt-oss-safeguard-20b`, before the move to Azure AI Foundry
  ([archive](../evaluation/results/archive/2026-12-groq/README.md)).
* Older write-ups: [E2E_RAG_EVALUATION.md](E2E_RAG_EVALUATION.md),
  [50K_RETRIEVAL_BENCHMARK.md](50K_RETRIEVAL_BENCHMARK.md), [performance.md](performance.md).
