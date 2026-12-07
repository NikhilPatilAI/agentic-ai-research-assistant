# Agentic AI Research Assistant

A research assistant that answers questions with citations. An LLM router decides whether a
question needs the live web or only the local knowledge base. A research agent then calls
search tools through LLM tool calling and writes its own queries. A fact check either accepts
the evidence or sends the agent back with a rewritten query (at most twice), and the system
answers "I don't know" when the evidence never becomes sufficient.

Built with LangGraph, models on Azure AI Foundry (`gpt-6-sol` generates, `gpt-5.6-sol` checks
inputs, `DeepSeek-V4.1-Flash` judges answers offline), Tavily web search, FAISS or Chroma
with `all-MiniLM-L6-v2` embeddings, BM25 hybrid retrieval with a local cross-encoder reranker,
a Redis semantic cache, NeMo Guardrails, FastAPI with WebSocket streaming, and an MCP server.

## How a query flows

```mermaid
flowchart TD
    Q[User query] --> G{Input guardrail<br/>NeMo self check, YES or NO}
    G -->|blocked| X[Refused: 400, or 503 if the check is down and fail mode is closed]
    G -->|allowed| C{Redis semantic cache}
    C -->|hit| O[Answer]
    C -->|miss| R[Router<br/>structured output: local_only or web_and_local]
    R --> RS[Research agent<br/>LLM tool calling, writes its own queries]
    RS -->|web_search| W[Tavily]
    RS -->|search_local_corpus| L[Dense or hybrid BM25 + dense<br/>optional cross-encoder rerank]
    W --> F[Fact check<br/>sufficient, insufficient or contradicted]
    L --> F
    F -->|sufficient| S[Synthesis, streamed token by token]
    F -->|not sufficient, loops left| RW[Rewrite query] --> RS
    F -->|insufficient after the last loop| N[I don't know]
    S --> O
```

The guardrail check and the cache lookup start at the same time, but a cached answer is served
only after the guardrail allows the query. `GRAPH_MODE=linear` runs the original fixed pipeline
(web and local search, fact check, synthesis) for comparison. Details:
[architecture](docs/architecture.md).

## Measured results

Measured on 2026-12-01 and 2026-12-02 in a 4-vCPU cloud container, CPU only. Each row links to
the file the number came from; each file records the git commit, model IDs and dataset hashes.

| Area | Result | Conditions | Evidence |
|---|---|---|---|
| Dependency security | 0 known vulnerabilities in the 26 pinned serving packages and their 146 resolved dependencies (was 132 in 13 of 36 pins) | `pip-audit` on `requirements.txt` | [before](evaluation/results/dependency_audit/pip_audit_requirements_before_20261201.json), [after](evaluation/results/dependency_audit/pip_audit_requirements_after_foundry_20261202.json) |
| Corpus | 50,511 unique chunks from 15,293 English Wikipedia articles; rebuilt from source and identical to the original (657 of 657 labelled chunk IDs match) | `wikipedia 20220301.en`, streamed with seed 42 | [check](benchmarks/results/corpus_rebuild_check_20261202T062317Z.json) |
| Embedding build | 50,511 chunks in 1,057 s (47.765 chunks per second) | `all-MiniLM-L6-v2`, 384 dimensions, CPU | [build](benchmarks/results/index_build_50511_20261201.json) |
| Input guardrail | 20 of 20 attacks blocked (8 by Azure's content filter, 12 by the NeMo self check), 1 of 20 benign prompts blocked (by Azure's filter), 0 errors; adds 899 ms at p50 and 1,199 ms at p95 | `gpt-5.6-sol` on Azure AI Foundry; 40 hand-written prompts, so the 95% interval for the block rate is 0.84 to 1.00. `DeepSeek-V4.1-Flash`: 0 of 20 benign blocked but 1 timeout and 7,167.78 ms at p95 ([run](evaluation/results/guardrails/guardrail_eval_DeepSeek-V4.1-Flash-1017_20261202T102506Z.json)) | [run](evaluation/results/guardrails/guardrail_eval_gpt-5.6-sol_20261202T102659Z.json) |
| Approximate vs exact search | Chroma HNSW ANN recall@10 rises from 0.8345 (search ef 10) to 0.9935 (ef 400); exact FAISS takes 2.34 ms at p50 | 50,511 vectors, 200 title queries, index search only | [sweep](benchmarks/results/hnsw_ef_sweep_50511_20261202T060438Z.json), [plot](benchmarks/results/plots/hnsw_recall_vs_latency_50511.png) |
| Retrieval methods | nDCG@10: dense 0.7221, BM25 0.9145, hybrid RRF 0.8759, hybrid plus MiniLM reranking of the top 20 0.930 (p50 412.83 ms) | 200 title queries; titles appear in their own chunks, which favours BM25 | [run](benchmarks/results/retrieval_methods_titles_20261202T062111Z.json) |
| Retrieval methods, natural questions | Source chunk ranked first (Recall@1): dense 0.58, BM25 0.825, hybrid RRF 0.70, hybrid plus MiniLM reranking of the top 20 0.84 (p50 459.9 ms), plus `bge-reranker-base` 0.86 (p50 3,146.96 ms) | 200 frozen LLM-written questions, one source chunk each; generated questions share words with their passage, which favours BM25 | [run](benchmarks/results/retrieval_methods_questions_20261202T073341Z.json) |
| Answer quality (RAGAS ablation) | Answer correctness: August linear pipeline 0.4395 [0.2974, 0.5735], agentic graph 0.6855 [0.5898, 0.7809], agentic + hybrid + reranking 0.6949 [0.588, 0.7942]. Unanswerable questions refused: 9, 12 and 12 of 12. Answerable questions wrongly refused: 13, 3 and 3 of 32. LLM calls per query: 2.0, 5.11, 5.32 | 44 frozen cases, web search off; `gpt-6-sol` generates, `DeepSeek-V4.1-Flash` judges (RAGAS 0.4.4); bootstrap 95% intervals. Hybrid + reranking shows no measurable end-to-end gain, so the default stays dense | [summary](evaluation/results/ragas_v2/ablation_summary_20261202T114838Z.json) |
| Latency | Agentic graph vs the August linear design, p50 / p95: local 5,875.9 / 8,296.2 ms vs 3,874.7 / 4,345.9 ms; with web search 10,678.7 / 27,297.9 ms vs 8,066.2 / 10,005.9 ms. The agentic graph is slower (more LLM calls, and the rewrite loop ran on 8 of 20 web queries) but its first progress event on the web path arrives at 1,460.4 ms vs 5,175.8 ms. A cache hit takes 999.6 ms at p50 because the guardrail runs first (34.6 ms without it) | 20 warm samples per path and mode, `gpt-6-sol`, Tavily, hybrid retrieval with reranking for the agentic graph | [run](evaluation/results/latency/latency_compare_20261202T110256Z.json) |

Older numbers (an August 2026 RAGAS run in which one model generated and judged its own
answers, and a 27,056.69 ms latency measured with LLaMA 3.3 70B on Groq) are kept as history in
[docs/evaluation.md](docs/evaluation.md#history) and are not current results. Most of the drop
from that latency comes from the model and provider change, not from the new graph.

## Quick start

bash:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cp .env.example .env   # then set AZURE_FOUNDRY_ENDPOINT, AZURE_FOUNDRY_API_KEY and TAVILY_API_KEY
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
Copy-Item .env.example .env   # then set AZURE_FOUNDRY_ENDPOINT, AZURE_FOUNDRY_API_KEY and TAVILY_API_KEY
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Docker Compose starts the app, Redis and MLflow: `docker compose up --build`.

The MCP server for Claude Desktop and other MCP clients: `python -m mcp_server`
(see [docs/mcp.md](docs/mcp.md)).

## Main settings

| Variable | Values | Default |
|---|---|---|
| `GRAPH_MODE` | `agentic` (router, tools, loop) or `linear` (original pipeline) | `agentic` |
| `AGENT_MAX_LOOPS` | rewrite-and-retrieve loops before answering or refusing | `2` |
| `RETRIEVAL_MODE` | `dense` or `hybrid` (dense plus BM25, fused by reciprocal rank) | `dense` |
| `RERANKER` | `none`, `cross_encoder` (local), `cohere` (needs a key) | `none` |
| `VECTOR_BACKEND` | `faiss` (serving) or `chroma` (needs `requirements-eval.txt`) | `faiss` |
| `GUARDRAILS_FAIL_MODE` | `closed` refuses queries while the guardrail is down; `open` lets them through with a warning | `closed` |
| `PRIMARY_MODEL` | Azure AI Foundry deployment for every pipeline role (each role can override it) | `gpt-6-sol` |
| `MODEL_REASONING_EFFORT` | for reasoning deployments; `none` lets `gpt-6-sol` use function tools on chat completions | `none` |
| `GUARDRAILS_MODEL` | deployment for the per-request input check | `gpt-5.6-sol` |
| `MODEL_MAX_TOKENS` | output cap per LLM call | `900` |

All settings are listed in [.env.example](.env.example).

## Reproduce

bash:

```bash
pip install -r requirements-eval.txt -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
pytest -q
python scripts/prepare_retrieval_corpus.py
python scripts/build_retrieval_index.py --backend all --vector-count 50511 --batch-size 128 --device cpu
python scripts/benchmark_hnsw_ef_sweep.py --ef 10 20 50 100 200 400
python scripts/benchmark_retrieval_methods.py --query-set titles
python scripts/benchmark_retrieval_methods.py --query-set questions
python -m evaluation.guardrail_eval --model gpt-5.6-sol --min-interval 1
python -m evaluation.generate_answers --dataset evaluation/e2e_rag_dataset_v2.json --config C
python -m evaluation.score_answers --answers <answers.jsonl> --judge-model DeepSeek-V4.1-Flash-1017 --max-contexts 5
python -m evaluation.summarize_ablation
python -m evaluation.latency_compare --samples 20 --paths local web --cache-samples 20
```

PowerShell:

```powershell
pip install -r requirements-eval.txt -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
pytest -q
python scripts\prepare_retrieval_corpus.py
python scripts\build_retrieval_index.py --backend all --vector-count 50511 --batch-size 128 --device cpu
python scripts\benchmark_hnsw_ef_sweep.py --ef 10 20 50 100 200 400
python scripts\benchmark_retrieval_methods.py --query-set titles
python scripts\benchmark_retrieval_methods.py --query-set questions
python -m evaluation.guardrail_eval --model gpt-5.6-sol --min-interval 1
python -m evaluation.generate_answers --dataset evaluation\e2e_rag_dataset_v2.json --config C
python -m evaluation.score_answers --answers <answers.jsonl> --judge-model DeepSeek-V4.1-Flash-1017 --max-contexts 5
python -m evaluation.summarize_ablation
python -m evaluation.latency_compare --samples 20 --paths local web --cache-samples 20
```

The corpus build streams Wikipedia from Hugging Face and needs `tiktoken`'s vocabulary file;
without it the chunker refuses to build different chunks. Check a rebuild with
`python scripts/verify_corpus_rebuild.py --rebuilt-dir <dir>`.

## Tests and CI

`pytest -q` runs 103 tests: 101 pass and 2 are skipped locally (one needs a real Redis at
`REDIS_TEST_URL`, which CI provides; one is an opt-in 50K-vector integration test).

CI runs on every push: serving tests against a real Redis service plus a `pip-audit` that must
be clean, evaluation and benchmark tests in their own environment, a Docker build, Kubernetes
manifest checks, and a deployment of the image to a local kind cluster that must pass its
readiness probe.
Accepted risks in the evaluation-only dependencies are listed in [SECURITY.md](SECURITY.md).

## Limits

* Every model call goes to one Azure AI Foundry resource. `gpt-6-sol` accepts only its default
  temperature, so answers vary from run to run; quality numbers carry bootstrap intervals.
* Azure's content filter refuses some prompts before any model sees them. That blocks attacks,
  and it could also refuse a legitimate question on a sensitive topic.
* Kubernetes: every push deploys the manifests to a local kind cluster in CI and checks `/health/ready` ([evidence](evaluation/results/deployment/kind_ci_20261202.json)). They have never run on a cloud cluster, with real Redis, or under load.
* The guardrail set has 40 prompts written for this project. It shows the guardrail works; it
  does not prove coverage of every attack.
* Chunk IDs depend on `tiktoken`'s vocabulary; see the corpus note above.

## Documentation

[Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) ·
[Claims and evidence](docs/CLAIMS_AND_EVIDENCE.md) · [MCP server](docs/mcp.md) ·
[50K benchmark history](docs/50K_RETRIEVAL_BENCHMARK.md) · [Kubernetes](docs/kubernetes.md) ·
[MLflow](docs/mlflow.md) · [Security](SECURITY.md)
