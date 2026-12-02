# Decisions

One short record per decision: context, options, decision, consequences. Newest last.
Numbers come from the result files linked in the [README](../README.md#measured-results).

## D1. Python 3.12 and split dependency files

* **Context.** On 2026-12-01 `pip-audit` found 132 known vulnerabilities in 13 of 36 pinned
  packages. Patched LangChain, LangGraph and NeMo Guardrails need Python 3.11 or newer, and
  numpy 2.5 needs 3.12. RAGAS, MLflow and Chroma pull in large trees the API never uses.
* **Options.** One file pinned to whatever resolves; or separate serving, evaluation and dev files.
* **Decision.** Python 3.12. `requirements.txt` holds serving code only and must audit clean in
  CI. `requirements-eval.txt` (RAGAS, MLflow, Chroma, plotting) runs in its own CI job.
* **Consequences.** The serving image is smaller and audits clean (0 known vulnerabilities).
  Five advisories without a fixed release remain in the eval set and are listed in
  [SECURITY.md](../SECURITY.md) with the reason each does not apply.

## D2. FAISS serves; Chroma is optional

* **Context.** All four Chroma advisories concern its HTTP server, which this project never runs,
  and none has a fix. Kubernetes already served a read-only FAISS snapshot.
* **Decision.** `VECTOR_BACKEND=faiss` by default; Chroma stays as an optional local backend
  and in the benchmark.
* **Consequences.** A serving install has no Chroma. Running with Chroma needs the eval file.

## D3. Input guardrail: NeMo self check, structured verdict, fail closed

* **Context.** The old config named flows that were never defined, so every request raised and
  the error handler returned `safe: True`. Blocks were found by searching reply text.
* **Options.** Regex only; NeMo self check; a dedicated classifier such as Llama Prompt Guard.
* **Decision.** NeMo's built-in `self check input` with a YES/NO prompt and a strict parser.
  Blocks are read from NeMo's activated-rails log and rail errors from its internal events,
  never from reply text. `GUARDRAILS_FAIL_MODE=closed` by default.
* **Consequences.** Fail closed means a guardrail outage refuses queries (HTTP 503) instead of
  letting unchecked ones through; readiness marks the guardrail critical in that mode.
  On Azure AI Foundry a second layer appears: Azure's own content filter refuses some prompts
  before any model sees them, and the guardrail records those as blocks. With `gpt-5.6-sol` it
  blocked 20/20 attacks (8 by Azure's filter, 12 by the self check) and 1/20 benign prompts (by
  Azure's filter), at p50 899 ms and p95 1,199 ms ([run](../evaluation/results/guardrails/guardrail_eval_gpt-5.6-sol_20261202T102659Z.json)).

## D4. The guardrail decides before any cached answer is served

* **Context.** The Redis cache was checked before the guardrail, so a cached answer skipped it.
* **Decision.** Start the guardrail check and the cache lookup together; serve a cached answer
  only after the guardrail allows the query.
* **Consequences.** Same safety as running them in sequence, without adding the cache lookup
  time to every request.

## D5. No output rail

* **Context.** Answers stream token by token over WebSocket.
* **Options.** Buffer the full answer and run an output rail; check after streaming (too late to
  unsend); no output rail.
* **Decision.** No output rail. Regex PII redaction still runs on HTTP answers.
* **Consequences.** Time to first token stays low. The project does not claim output rails.

## D6. Models: Azure AI Foundry only; `gpt-6-sol` generates, DeepSeek checks and judges

* **Context.** The project first moved to `qwen/qwen3.8-27b` on Groq, because Groq no longer
  listed LLaMA 3.3 70B. Groq's free tier then capped Qwen at 200,000 tokens per day, which
  stopped the evaluation after 33 of 44 cases of the first configuration
  ([evidence](../evaluation/results/provider_snapshots/groq_daily_cap_20261202.json)). One provider with
  enough quota for every role was simpler than a mix of free tiers.
* **Options.** On one Azure AI Foundry resource: `gpt-6-sol`, `gpt-6-astra`, `gpt-5.6-sol`
  and `DeepSeek-V4.1-Flash-1017`, all behind one OpenAI-compatible v1 endpoint and one key.
* **Decision.** `gpt-6-sol` for every pipeline role (router, research, fact check, rewrite,
  synthesis) with `reasoning_effort=none`; `gpt-5.6-sol` for the input guardrail;
  `DeepSeek-V4.1-Flash-1017` as the RAGAS judge.
* **Why.** On chat completions, `gpt-6-sol` accepts function tools only with reasoning effort
  `none`; `gpt-6-astra` refused them at every effort tried; none of the GPT deployments accepts
  a non-default temperature
  ([snapshot](../evaluation/results/provider_snapshots/foundry_20261202T102408Z.json)).
  For the guardrail, which runs on every request, the tail matters more than the median. On the
  40 labelled prompts DeepSeek was faster at p50 (569.98 ms vs 899 ms) but had a p95 of 7,167.78 ms and
  one timeout; `gpt-5.6-sol` stayed under 1,384.98 ms ([DeepSeek](../evaluation/results/guardrails/guardrail_eval_DeepSeek-V4.1-Flash-1017_20261202T102506Z.json), [gpt-5.6-sol](../evaluation/results/guardrails/guardrail_eval_gpt-5.6-sol_20261202T102659Z.json)).
  DeepSeek judges because it is a different model family from the generator.
* **Consequences.** Generator outputs are not deterministic (temperature is fixed at the
  default), so quality numbers come with bootstrap intervals. Azure's own content filter
  refuses some prompts before any model sees them; the guardrail counts that as a block by
  the `azure_content_filter` layer. The judge-independence check compares the model name each
  response reports, because deployment names are free text. Results files hide the resource
  name in the endpoint.

## D7. Exact search at this scale; HNSW parameters set explicitly

* **Context.** The August benchmark compared exact FAISS with Chroma's HNSW at chromadb 0.5.5's
  default search ef of 10. chromadb 1.x changed that default to 100.
* **Decision.** Set every HNSW parameter explicitly (M 16, ef_construction 100, ef_search 100)
  and judge HNSW by recall against exact search. Serve with exact FAISS.
* **Consequences.** At 50,511 vectors exact FAISS takes 2.34 ms at p50, and HNSW needs ef 400
  (2.5484 ms) to reach 0.9935 recall. HNSW becomes worth it at millions of vectors, not here.

## D8. Hybrid retrieval with reciprocal rank fusion

* **Context.** "Hybrid" used to mean web plus local search; its keyword path was a substring
  count whose results were always cut off.
* **Decision.** BM25 (bm25s, Lucene variant, stemming) plus dense search, fused by reciprocal
  rank fusion with k = 60 so the two score scales never need calibrating.
* **Consequences.** On title queries BM25 alone beats hybrid (nDCG@10 0.9145 vs 0.8759), because
  titles appear in their own chunks. On the 200 frozen natural questions BM25 still leads on the
  first hit (source-chunk Recall@1: BM25 0.825, hybrid 0.70, dense 0.58), and hybrid leads on
  graded nDCG@10 by a hair (0.7595 vs 0.7557 for BM25 and 0.6957 for dense). The questions were
  written by an LLM from the source passage, so they share words with it; that favours BM25 and
  is a known bias of generated benchmarks. Hybrid costs 1.9 ms more than dense at p50 (15.9 vs 14.0 ms)
  ([results](../benchmarks/results/retrieval_methods_questions_20261202T073341Z.json)).
* **Serving default: dense.** End to end, hybrid retrieval with reranking (ablation config C) gave
  no measurable gain over dense retrieval (config B): answer correctness 0.6949 vs 0.6855 with
  nearly identical 95% intervals, on 44 cases. The agent searches several times and reads up to 8
  chunks, which hides the first-hit difference. Hybrid alone was not run end to end. So
  `RETRIEVAL_MODE=dense` stays the default and hybrid is a switch, worth turning on when the
  agent gets fewer searches or a smaller context ([ablation](../evaluation/results/ragas_v2/ablation_summary_20261202T114838Z.json)).

## D9. Local cross-encoder reranker

* **Decision.** `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 20 when reranking is on;
  Cohere stays optional. A reranker failure keeps the original candidates instead of failing
  retrieval. Reranking is off by default (`RERANKER=none`): end to end it added 1,445.68 ms at p50
  per query (config C vs B) with no measurable quality gain.
* **Consequences.** On title queries it lifts hybrid nDCG@10 from 0.8759 to 0.930 for 412.83 ms of CPU at p50. On the 200 frozen questions it lifts hybrid Recall@1 from 0.70 to 0.84 and
  MRR@10 from 0.8047 to 0.8913, at 459.9 ms p50 for the whole retrieval step. Fifty candidates add
  0.01 Recall@1 for more than twice the time (1,077.61 ms). `bge-reranker-base` reaches 0.86
  Recall@1 at 3,146.96 ms, so it is not worth it on CPU.

## D10. Agentic graph: router, one tool-calling turn per pass, loop at the graph level

* **Context.** The graph was a fixed pipeline with no conditional edges and no tool calling.
* **Options.** A prebuilt ReAct agent looping inside one node; explicit graph nodes.
* **Decision.** Explicit nodes: router (structured output), research (one LLM turn with
  `bind_tools`, tools run in parallel), fact check (structured verdict), rewrite, then synthesis
  or "I don't know". The retry loop lives in the graph, bounded by `AGENT_MAX_LOOPS=2`.
* **Consequences.** Every decision is visible in state and in API responses, and loop
  termination is tested. `GRAPH_MODE=linear` keeps the old pipeline for comparison. On 44 cases
  the graph raised answer correctness from 0.4395 to 0.6855 (non-overlapping 95% intervals),
  refused 12 of 12 unanswerable questions (the linear pipeline 9), and wrongly refused 3 of 32
  answerable ones (the linear pipeline 13) ([ablation](../evaluation/results/ragas_v2/ablation_summary_20261202T114838Z.json)). The price: 5.11 LLM calls per query
  instead of 2.0, and slower answers; with web search, p50 10,678.7 ms vs 8,066.2 ms and p95
  27,297.9 ms vs 10,005.9 ms, because the loop ran on 8 of 20 web queries ([latency](../evaluation/results/latency/latency_compare_20261202T110256Z.json)).

## D11. Shared rate limit in Redis

* **Context.** The limiter was a per-process dict: the limit multiplied with replicas, reset on
  restart, and never saw WebSocket traffic.
* **Decision.** A sliding-window log per client in a Redis sorted set, updated by one Lua script
  so check and record are atomic. Fall back to a per-process window if Redis is down.
* **Consequences.** On a real Redis, two limiters and 16 threads admitted exactly 30 of 100
  requests at a limit of 30. During a Redis outage the limit is per pod again, logged once.

## D12. Evidence rules for results

* **Decision.** Every result file records the git commit, a dirty flag, model IDs and dataset
  hashes. Measurements run from a git worktree pinned to a commit, so ongoing edits cannot leak
  into a measured run. Generation and scoring run as separate steps, and the scorer refuses a
  judge from the generator's model family.
* **Consequences.** A dirty or self-judged result is visible from the file itself.
