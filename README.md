# Agentic AI Research Assistant

Production-oriented research assistant using LangGraph, concurrent web/local retrieval, selectable Chroma or FAISS storage, Groq or OpenRouter generation, Redis semantic caching, true provider token streaming, LangSmith tracing, and MLflow experiment tracking.

## Architecture

```mermaid
flowchart TD
    Q[Query] --> C{Redis semantic cache}
    C -->|safe hit| O[HTTP or WebSocket response]
    C -->|miss| G[Input guardrails]
    G --> P[LangGraph parallel evidence node]
    P --> W[Tavily web research]
    P --> L[Local hybrid retrieval]
    L --> V{VECTOR_BACKEND}
    V --> CH[Chroma]
    V --> FA[Persistent FAISS IndexFlatIP]
    L --> R[Cohere reranking policy]
    W --> F[Evidence check]
    R --> F
    F --> S[Groq synthesis astream]
    S --> O
    P -. traces .-> LS[LangSmith]
    S -. experiments .-> MF[MLflow]
```

The HTTP endpoint remains non-streaming. The WebSocket endpoint emits real provider deltas as `{"type":"token","delta":"..."}` before `complete`; cached answers return a cache stage and completion without pretending to generate tokens.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Configure keys in `.env`, then:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Docker Compose starts the app, Redis, and a persistent local MLflow server:

```powershell
docker compose up --build
```

## Configuration

Model roles use `PRIMARY_MODEL`, `RESEARCH_MODEL`, `FACT_CHECK_MODEL`, and `SYNTHESIS_MODEL`. `AB_TEST_MODEL_A/B` are reserved for evaluation. Model temperature, timeout, maximum tokens, and retries are configurable. `VECTOR_BACKEND=chroma|faiss` selects exactly one local backend; no simultaneous hybrid-backend claim is made.

LLaMA 4 Scout is not available in the configured Groq account snapshot from 2026-08-12. The integration detects capabilities and refuses to report an A/B comparison unless both exact model IDs are callable.

## Verified results (2026-08-12)

- Tests: 33 passed, including the opt-in persisted 50K evidence gate.
- Indexed and benchmarked 50,511 unique English Wikipedia chunks using 384-dimensional `all-MiniLM-L6-v2` embeddings across persistent ChromaDB and FAISS backends. The evidence gate verified both counts, reloads, metadata, and application retrieval. See [the measured 50K report](docs/50K_RETRIEVAL_BENCHMARK.md).
- FAISS/Chroma controlled retrieval: 10 documents, 5 queries, 20 repetitions/query; top-3 overlap 1.0. Mean retrieval was 13.033 ms for FAISS and 15.061 ms for Chroma. Process RSS deltas are approximate.
- Live latency (5 warm samples): cache-hit HTTP p50/p95 112.02/121.66 ms; local RAG completion 3465.06/4124.22 ms; web RAG 27326.64/28582.06 ms; full workflow 27056.69/27702.00 ms; full TTFT 25840.13/26677.36 ms.
- Sub-3-second full completion was **not** achieved.
- Cache benchmark observed 34.09% fewer external call attempts, but Groq daily rate limits caused synthesis fallbacks. This run is not valid for a resume metric.
- MLflow run IDs are recorded in `evaluation/results/*.json`.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.retrieval_benchmark
.\.venv\Scripts\python.exe -m evaluation.latency_benchmark --repetitions 5
.\.venv\Scripts\python.exe -m evaluation.semantic_cache_benchmark
.\.venv\Scripts\python.exe -m evaluation.model_ab
.\.venv\Scripts\python.exe scripts\verify_50k_claim.py
mlflow ui --backend-store-uri .\mlruns --port 5000
docker compose up --build
kubectl apply -f deploy\kubernetes\namespace.yaml
kubectl apply -f deploy\kubernetes\configmap.yaml -f deploy\kubernetes\secrets.yaml -f deploy\kubernetes\faiss-pvc.yaml -f deploy\kubernetes\deployment.yaml -f deploy\kubernetes\service.yaml -f deploy\kubernetes\hpa.yaml -f deploy\kubernetes\pdb.yaml -f deploy\kubernetes\ingress.yaml
```

See [architecture](docs/architecture.md), [evaluation](docs/evaluation.md), [performance](docs/performance.md), [50K retrieval benchmark](docs/50K_RETRIEVAL_BENCHMARK.md), [MLflow](docs/mlflow.md), [Kubernetes](docs/kubernetes.md), and [resume evidence](docs/RESUME_CLAIM_EVIDENCE.md).

## Strict end-to-end RAGAS evaluation

The strict CLI runs the real LangGraph pipeline and RAGAS 0.1.21 against the fixed,
source-backed Wikipedia evaluation set. It never labels heuristic scores as RAGAS.
The OpenCode path uses the installed native CLI and its built-in free models. A live
two-case gate with `opencode/nemotron-3.5-lightning-free` completed all four RAGAS
metrics with no fallbacks. The full continuation passed 52 tests (1 skipped), then
stopped at case 3 when a RAGAS task exceeded the strict 600-second timeout.

```powershell
.\.venv\Scripts\python.exe -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --pipeline-retries 1 --verify-tests --resume
```

See [the evaluation protocol](docs/E2E_RAG_EVALUATION.md) for smoke, hybrid, pacing,
checkpoint/resume, validity, and artifact details.
