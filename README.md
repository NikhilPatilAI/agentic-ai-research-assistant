# Agentic AI Research Assistant

A production-grade multi-agent AI system built with LangGraph that combines
real-time web search, semantic vector retrieval, hallucination detection, and
streaming responses, with robust local evaluation and optional RAGAS scoring.

## Architecture

```text
User Query
    |
    v
[Redis Semantic Cache] ---- HIT --> Return Cached Answer
    | MISS
    v
[NeMo Guardrails] -- BLOCKED --> Return Safety Message
    | SAFE
    v
+-------------------------------------+
|         LangGraph State Machine     |
|                                     |
|  [Research Agent]                   |
|       | Tavily web search           |
|       v                             |
|  [Retrieval Agent]                  |
|       | ChromaDB + Cohere reranking |
|       v                             |
|  [Fact-Check Agent]                 |
|       | Hallucination detection     |
|       v                             |
|  [Synthesis Agent]                  |
|       | Pydantic structured output  |
+-------------------------------------+
    |
    v
[FastAPI + WebSocket Streaming]
    |
    v
[LangSmith Observability Traces]
    |
    v
[Evaluation Dashboard]
```

## Quick Start

```bash
git clone https://github.com/nikhilpatil/agentic-ai-research-assistant
cd agentic-ai-research-assistant
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

```bash
cp .env.example .env
# Edit .env with your API keys
```

```bash
docker-compose up -d
```

Or run locally:

```bash
python api/main.py
```

Open `http://localhost:8000`.

## API Keys Required

| Service | Purpose | Get Key |
|---------|---------|---------|
| Groq | LLM inference | console.groq.com |
| Tavily | Web search | tavily.com |
| Cohere | Reranking | cohere.com |
| LangSmith | Observability | smith.langchain.com |

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/v1/query` | Run a research query |
| WS | `/api/v1/ws/query` | Stream a research query |
| POST | `/api/v1/ingest` | Ingest local document paths |
| POST | `/api/v1/upload` | Upload and ingest PDF/TXT/DOCX files |
| GET | `/api/v1/documents` | List uploaded documents |
| DELETE | `/api/v1/documents/{filename}` | Remove uploaded document and vector entries |
| GET | `/api/v1/retrieval/stats` | Inspect Chroma collection stats |
| GET | `/api/v1/evaluate` | Run local evaluation or optional RAGAS |
| GET | `/api/v1/cache/stats` | Inspect semantic cache |
| DELETE | `/api/v1/cache/clear` | Clear semantic cache |
| GET | `/api/v1/sessions` | List saved research sessions |
| GET | `/api/v1/sessions/{session_id}` | Read a saved session |
| GET | `/api/v1/export/{session_id}?format=markdown` | Export a session report |
| GET | `/api/v1/metrics` | Query usage and quality metrics |
| DELETE | `/api/v1/metrics` | Reset local usage metrics |
| GET | `/api/v1/health/providers` | Check provider configuration without exposing secrets |
| GET | `/api/v1/health/readiness` | Check provider, cache, and vector-store readiness |
| GET | `/health` | Health check |

## Key Features

- Multi-agent orchestration with LangGraph
- Hybrid retrieval with Tavily web search and ChromaDB vector search
- Cohere cross-encoder reranking
- Redis semantic caching
- Fact-checking and source grounding
- Query planning, answer styles, evidence excerpts, and claim checks
- Source quality scoring, confidence explanations, and contradiction warnings
- NeMo Guardrails input and output filtering
- LangSmith tracing
- WebSocket streaming UI
- Session history, markdown export, document upload, and operational metrics
- Local evaluation fallback with optional RAGAS evaluation
- Rate limiting, upload limits, timeout handling, security headers, and configurable CORS
- Docker Compose deployment

## Local Development

```bash
pip install -r requirements.txt
pytest
python api/main.py
```

The app tolerates missing API keys for local smoke tests, but live web search,
LLM synthesis, reranking, and tracing require the keys in `.env`. The default
Groq model is `llama-3.3-70b-versatile`.

Set `EVALUATION_BACKEND=ragas` to run RAGAS. The default `heuristic` evaluator
keeps `/api/v1/evaluate` available in local development without external
evaluator credentials.

Set `ADMIN_API_KEY` to require `X-Admin-Key` on destructive endpoints such as
document deletion, cache clearing, metric reset, and uploads. Leave it empty for
local-only development.
