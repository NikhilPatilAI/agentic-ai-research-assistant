# Architecture

## Request path

```mermaid
flowchart TD
    Q[HTTP POST /api/v1/query<br/>or WebSocket /api/v1/ws/query] --> RL{Rate limit<br/>Redis sliding window}
    RL -->|over limit| E429[429 or rate_limited event]
    RL --> RX{Regex injection check}
    RX -->|2+ patterns| E400[400]
    RX --> GC[Guardrail check and cache lookup start together]
    GC --> G{Input guardrail verdict}
    G -->|blocked| B[400, or 503 if the check is down and fail mode is closed]
    G -->|allowed| C{Cached answer?}
    C -->|yes| OUT[Response]
    C -->|no| GRAPH[LangGraph]
    GRAPH --> OUT
```

## The agentic graph (`GRAPH_MODE=agentic`, default)

```mermaid
flowchart LR
    R[router] --> RS[research]
    RS --> F[factcheck]
    F -->|sufficient| S[synthesis]
    F -->|insufficient or contradicted, loops left| RW[rewrite]
    RW --> RS
    F -->|insufficient, no loops left| N[refuse: I don't know]
    F -->|contradicted, no loops left| S
```

| Node | What it does | LLM call | Code |
|---|---|---|---|
| router | Chooses `local_only` or `web_and_local`. Skipped when the request disables web or local search. | Structured output (`RouteDecision`) | `agents/agentic.py: run_router` |
| research | The model sees the allowed tools and writes its own queries; the graph runs the calls in parallel and merges results (up to 5 web, 8 local). | Tool calling (`bind_tools`) | `run_tool_research`, `agents/tools.py` |
| factcheck | Returns `sufficient`, `insufficient` or `contradicted`, what is missing, and supporting sources. | Structured output (`EvidenceVerdict`) | `run_structured_factcheck` |
| rewrite | Writes a new query from what was missing; counts a loop. | Structured output (`QueryRewrite`) | `run_rewrite` |
| synthesis | Cited answer; streamed token by token on WebSocket. | Plain completion | `agents/synthesis_agent.py` |
| refuse | "I don't know", with how many searches were tried and what was missing. | None | `run_refusal` |

`AGENT_MAX_LOOPS` (default 2) bounds the loop, and LangGraph's recursion limit (40) is a second
guard. Every LLM step has a deterministic fallback, so a provider failure produces a warning and
a degraded answer instead of an exception.

State lives in one `AgentState` TypedDict (`core/state.py`). LangGraph keeps only declared keys,
so every key a node writes must be declared there. `route`, `tool_calls`, `loop_count`,
`factcheck_verdict`, `llm_calls` and `timings` are returned in API responses.

## Tools

| Tool | Backend |
|---|---|
| `web_search(query)` | Tavily, basic depth, no raw page content, 10 s timeout, 5 results |
| `search_local_corpus(query)` | `retrieval/search.py`: dense (FAISS `IndexFlatIP` or Chroma HNSW) or hybrid (dense plus BM25, reciprocal rank fusion with k = 60), then an optional reranker (`none`, local cross-encoder, Cohere) |

The same two capabilities are exposed to other agents as an MCP server
(`mcp_server/server.py`, [docs](mcp.md)).

## The linear graph (`GRAPH_MODE=linear`)

The original pipeline, kept for comparison: web search (an LLM plans two queries) and local
search run in parallel, then fact check, then synthesis, always in that order.

## Data and indexes

* Corpus: 50,511 unique chunks from 15,293 English Wikipedia articles (`20220301.en`), 256
  tokens with 32 overlap, deterministic SHA-256 chunk IDs. Rebuilding requires `tiktoken`'s
  vocabulary; without it the chunker refuses to build different chunks.
* Embeddings: `all-MiniLM-L6-v2`, 384 dimensions, normalized, so inner product is cosine.
* FAISS: exact `IndexFlatIP`, records in JSON next to the index. Kubernetes mounts a prebuilt
  snapshot read-only; ingestion is disabled there.
* BM25: built over the same chunks and saved next to the FAISS index.

## Cross-cutting pieces

* **Guardrails** (`core/guardrails.py`): built once at startup; see [decisions](DECISIONS.md#d3-input-guardrail-nemo-self-check-structured-verdict-fail-closed).
* **Rate limit** (`api/rate_limit.py`): Redis Lua sliding window shared by all replicas, also
  applied to each WebSocket query.
* **Semantic cache** (`cache/redis_cache.py`): embedding similarity plus scope checks for model,
  knowledge-base version, style, dates, numbers and entities.
* **Observability**: LangSmith tracing through LangChain; MLflow (SQLite store) for experiments.
* **Deployment**: Docker image with serving dependencies only; Kubernetes manifests with probes,
  HPA, PDB and WebSocket-friendly ingress settings, deployed to a local kind cluster in CI.
