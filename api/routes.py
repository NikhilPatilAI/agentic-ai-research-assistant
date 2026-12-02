"""
FastAPI routes: REST endpoints + WebSocket streaming.
"""

import asyncio
import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from api.rate_limit import limiter
from api.schemas import (
    CacheStats,
    EvaluationResponse,
    IngestRequest,
    IngestResponse,
    DocumentInfo,
    ProviderHealthResponse,
    QueryRequest,
    ReadinessResponse,
    ResearchResponse,
    RetrievalStats,
    SessionDetail,
    SessionSummary,
)
from cache.redis_cache import cache
from core.graph import run_pipeline, stream_pipeline
from core.model_provider import get_model_provider
from core.guardrails import GuardrailVerdict, check_input, guardrail_stats
from core.metrics import record_query, reset as reset_metrics, summary as metrics_summary
from core.security import input_risk, redact_pii
from core.session_store import add_turn, delete_session, ensure_session, get_session, list_sessions
from core.source_utils import (
    answer_quality,
    citations_from_state,
    claim_checks,
    clean_text,
    confidence_explanation,
    contradiction_flags,
    cost_estimate,
    evidence_from_state,
)
from evaluation.ragas_eval import run_ragas_evaluation
from retrieval.vectorstore import collection_stats, delete_document, ingest_documents, list_documents
from cache.redis_cache import cache_fingerprint

router = APIRouter()
UPLOAD_DIR = Path("data/sample_documents")
PIPELINE_TIMEOUT_SECONDS = int(os.getenv("PIPELINE_TIMEOUT_SECONDS", "120"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
ALLOWED_DOC_SUFFIXES = {".pdf", ".txt", ".docx"}


def _admin_allowed(submitted_key: str | None) -> bool:
    configured_key = os.getenv("ADMIN_API_KEY", "").strip()
    if not configured_key:
        return True
    return submitted_key == configured_key


async def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    if not _admin_allowed(x_admin_key):
        raise HTTPException(status_code=401, detail="Admin key required.")


def _agent_steps(result: dict) -> list[dict]:
    timings = result.get("agent_timings", {})
    statuses = result.get("agent_statuses", {})
    if result.get("graph_mode") == "agentic":
        details = {
            "router": f"route: {result.get('route') or 'n/a'}",
            "research": f"{len(result.get('tool_calls') or [])} tool calls, {len(result.get('web_results', []))} web, {len(result.get('retrieved_chunks', []))} local",
            "factcheck": f"verdict: {result.get('factcheck_verdict') or 'n/a'}",
            "rewrite": f"{result.get('loop_count', 0)} loop(s)",
            "synthesis": f"{result.get('confidence_score', 0.0):.0%} confidence",
            "refuse": "answered I don't know",
        }
        return [
            {"name": name.capitalize(), "status": statuses.get(name, "complete"), "detail": detail, "latency_ms": float(timings.get(name, 0.0))}
            for name, detail in details.items()
            if name in timings
        ]
    return [
        {
            "name": "Research",
            "status": statuses.get("research", "complete"),
            "detail": f"{len(result.get('web_results', []))} web sources",
            "latency_ms": float(timings.get("research", 0.0)),
        },
        {
            "name": "Retrieval",
            "status": statuses.get("retrieval", "complete"),
            "detail": f"{len(result.get('retrieved_chunks', []))} local chunks",
            "latency_ms": float(timings.get("retrieval", 0.0)),
        },
        {
            "name": "Fact-check",
            "status": statuses.get("factcheck", "complete"),
            "detail": "grounded" if result.get("is_grounded") else "low grounding",
            "latency_ms": float(timings.get("factcheck", 0.0)),
        },
        {
            "name": "Synthesis",
            "status": statuses.get("synthesis", "complete"),
            "detail": f"{result.get('confidence_score', 0.0):.0%} confidence",
            "latency_ms": float(timings.get("synthesis", 0.0)),
        },
    ]


def _research_response(request: QueryRequest, result: dict) -> ResearchResponse:
    warnings = list(result.get("warnings", []))
    citations = citations_from_state(result)
    evidence = evidence_from_state(result)
    for source in evidence:
        source["title"] = clean_text(source.get("title", ""))
        source["excerpt"] = clean_text(source.get("excerpt", ""))

    contradictions = contradiction_flags(evidence)
    warnings.extend(contradictions)

    if result.get("source_quality", 0.0) and result.get("source_quality", 0.0) < 0.7:
        warnings.append("Source quality is mixed; review evidence before relying on the answer.")
    if not citations:
        warnings.append("No clickable citations were produced.")

    if not citations:
        citations = [
            {"title": item, "url": item, "source_type": "web", "quality_score": 0.0}
            for item in result.get("citations", [])
        ]

    answer = clean_text(result["final_answer"])

    return ResearchResponse(
        session_id=request.session_id,
        query=request.query,
        query_type=result.get("query_type", "factual"),
        answer_style=result.get("answer_style", request.answer_style),
        subquestions=result.get("subquestions", []),
        answer=answer,
        key_facts=[clean_text(item) for item in result.get("key_facts", [])],
        citations=citations,
        evidence=evidence,
        follow_up_questions=[clean_text(item) for item in result.get("follow_up_questions", [])],
        confidence_score=result["confidence_score"],
        source_quality=float(result.get("source_quality", 0.0)),
        cache_hit=result["cache_hit"],
        latency_ms=result["latency_ms"],
        warnings=warnings,
        contradictions=contradictions,
        confidence_explanation=confidence_explanation(result, evidence),
        cost_estimate=cost_estimate(answer, result, evidence),
        agent_steps=_agent_steps(result),
        claim_checks=claim_checks(answer, evidence),
        answer_quality=answer_quality(result, evidence),
        graph_mode=result.get("graph_mode", ""),
        route=result.get("route", ""),
        route_reason=result.get("route_reason", ""),
        tool_calls=list(result.get("tool_calls") or []),
        loop_count=int(result.get("loop_count", 0)),
        factcheck_verdict=result.get("factcheck_verdict", ""),
        answer_refused=bool(result.get("answer_refused", False)),
        llm_calls=dict(result.get("llm_calls") or {}),
    )


def _cache_key(request: QueryRequest) -> str:
    return cache_fingerprint(
        request.query,
        model=get_model_provider("synthesis").model,
        knowledge_base_version=os.getenv("KNOWLEDGE_BASE_VERSION", "local-v1"),
        answer_style=request.answer_style,
        web_enabled=request.include_web_search,
        vector_enabled=request.include_vector_search,
    )


FAIL_OPEN_WARNING = "The input safety check was unavailable; this request was processed in fail-open mode."


async def _guarded_cache_lookup(request: QueryRequest) -> tuple[GuardrailVerdict, dict | None]:
    """Run the input guardrail before any cached answer can be served.

    The guardrail check and the cache lookup start together to save time, but the cached
    answer is returned only if the guardrail allows the query.
    """
    guard = asyncio.create_task(check_input(request.query))
    try:
        cached = await asyncio.to_thread(cache.get, _cache_key(request))
    except Exception:
        cached = None
    verdict = await guard
    return verdict, (cached if verdict.allowed else None)


def _guardrail_http_error(verdict: GuardrailVerdict) -> HTTPException:
    status_code = 503 if verdict.status == "error" else 400
    return HTTPException(status_code=status_code, detail=verdict.reason or "Request blocked.")


def _as_bool(value, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _safe_ingest_paths(file_paths: list[str]) -> list[str]:
    root = UPLOAD_DIR.resolve()
    safe_paths = []
    for raw_path in file_paths:
        target = Path(raw_path).resolve()
        if not str(target).startswith(str(root)):
            raise HTTPException(status_code=400, detail=f"Path outside upload directory: {Path(raw_path).name}")
        if target.suffix.lower() not in ALLOWED_DOC_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {target.name}")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Document not found: {target.name}")
        safe_paths.append(str(target))
    return safe_paths


def _unique_upload_path(filename: str) -> Path:
    target = UPLOAD_DIR / filename
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    counter = 2
    while True:
        candidate = UPLOAD_DIR / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


@router.post("/query", response_model=ResearchResponse)
async def query_endpoint(request: QueryRequest):
    """
    Main research query endpoint.
    Checks Redis cache first, then runs full agentic pipeline.
    """
    risk = input_risk(request.query)
    if risk["blocked"]:
        raise HTTPException(status_code=400, detail="Prompt-injection pattern detected.")

    verdict, cached = await _guarded_cache_lookup(request)
    if not verdict.allowed:
        raise _guardrail_http_error(verdict)

    if cached:
        session_id = ensure_session(request.session_id, request.query)
        cached["session_id"] = session_id
        if verdict.status == "error":
            cached.setdefault("warnings", []).append(FAIL_OPEN_WARNING)
        add_turn(session_id, request.query, cached)
        record_query(cached)
        return ResearchResponse(**cached)

    try:
        result = await asyncio.wait_for(
            run_pipeline(
                request.query,
                answer_style=request.answer_style,
                include_web_search=request.include_web_search,
                include_vector_search=request.include_vector_search,
            ),
            timeout=PIPELINE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Research pipeline timed out.") from exc

    session_id = ensure_session(request.session_id, request.query)
    request.session_id = session_id
    response = _research_response(request, result)
    if risk["flags"]:
        response.warnings.append("Potential prompt-injection language detected and isolated.")
    if verdict.status == "error":
        response.warnings.append(FAIL_OPEN_WARNING)
    response.answer = redact_pii(response.answer)
    dumped = response.model_dump()
    cache.set(_cache_key(request), dumped)
    add_turn(session_id, request.query, dumped)
    record_query(dumped)
    return response


@router.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """
    WebSocket endpoint for real-time streaming responses.
    Streams status updates, answer text, and structured metadata.
    """
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_text()
            try:
                request_data = json.loads(data)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON request."})
                continue
            query = request_data.get("query", "")
            try:
                request = QueryRequest(
                    query=query,
                    session_id=request_data.get("session_id"),
                    answer_style=request_data.get("answer_style", "concise"),
                    include_web_search=_as_bool(request_data.get("include_web_search"), True),
                    include_vector_search=_as_bool(request_data.get("include_vector_search"), True),
                )
            except ValidationError as exc:
                await websocket.send_json({"type": "error", "message": exc.errors()[0].get("msg", "Invalid request.")})
                continue

            # The HTTP rate-limit middleware never sees WebSocket traffic, so each query is
            # checked here against the same shared limiter.
            decision = limiter.hit(websocket.client.host if websocket.client else "unknown")
            if not decision.allowed:
                await websocket.send_json(
                    {"type": "error", "code": "rate_limited", "message": "Rate limit exceeded. Try again shortly.",
                     "retry_after_seconds": decision.retry_after_seconds}
                )
                continue

            risk = input_risk(request.query)
            if risk["blocked"]:
                await websocket.send_json({"type": "error", "message": "Prompt-injection pattern detected."})
                continue

            verdict, cached = await _guarded_cache_lookup(request)
            if not verdict.allowed:
                code = "guardrail_unavailable" if verdict.status == "error" else "guardrail_block"
                await websocket.send_json({"type": "error", "code": code, "message": verdict.reason})
                continue
            await websocket.send_json(
                {"type": "stage", "stage": "guardrails", "status": verdict.status, "latency_ms": verdict.latency_ms}
            )

            if cached:
                session_id = ensure_session(request.session_id, request.query)
                cached["session_id"] = session_id
                cached["cache_hit"] = True
                if verdict.status == "error":
                    cached.setdefault("warnings", []).append(FAIL_OPEN_WARNING)
                cached_response = ResearchResponse(**cached)
                dumped = cached_response.model_dump()
                add_turn(session_id, request.query, dumped)
                record_query(dumped)

                await websocket.send_json({"type": "stage", "stage": "cache", "status": "hit"})
                await websocket.send_json({"type": "complete", **dumped})
                continue

            try:
                stream = stream_pipeline(
                    request.query,
                    answer_style=request.answer_style,
                    include_web_search=request.include_web_search,
                    include_vector_search=request.include_vector_search,
                )
                deadline = asyncio.get_running_loop().time() + PIPELINE_TIMEOUT_SECONDS
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    try:
                        event = await asyncio.wait_for(stream.__anext__(), timeout=max(remaining, 0.001))
                    except StopAsyncIteration:
                        break
                    if event["type"] != "complete":
                        await websocket.send_json(event)
                        continue

                    result = event["state"]
                    session_id = ensure_session(request.session_id, request.query)
                    request.session_id = session_id
                    response = _research_response(request, result)
                    if risk["flags"]:
                        response.warnings.append("Potential prompt-injection language detected and isolated.")
                    if verdict.status == "error":
                        response.warnings.append(FAIL_OPEN_WARNING)
                    response.answer = redact_pii(response.answer)
                    dumped = response.model_dump()
                    dumped["timings"] = event.get("timings", {})
                    cache.set(_cache_key(request), response.model_dump())
                    add_turn(session_id, request.query, response.model_dump())
                    record_query(response.model_dump())
                    await websocket.send_json({"type": "complete", **dumped})
            except asyncio.CancelledError:
                raise
            except WebSocketDisconnect:
                raise
            except TimeoutError:
                await websocket.send_json({"type": "error", "code": "pipeline_timeout", "message": "Research pipeline timed out."})
            except Exception as exc:
                await websocket.send_json({"type": "error", "code": "pipeline_error", "message": f"{type(exc).__name__}: {exc}"})

    except WebSocketDisconnect:
        pass


def dependency_health() -> list[dict]:
    """Dependency status with explicit traffic-impact classification."""
    items = []
    model_configured = bool(os.getenv("GROQ_API_KEY")) and not os.getenv("GROQ_API_KEY", "").startswith("your_")
    items.append({"name": "model_provider", "status": "configured" if model_configured else "missing", "criticality": "critical"})
    try:
        stats = collection_stats()
        items.append({"name": "vector_store", "status": stats["status"], "criticality": "critical", "detail": stats.get("backend")})
    except Exception as exc:
        items.append({"name": "vector_store", "status": "unreachable", "criticality": "critical", "detail": str(exc)})
    try:
        cache.client.ping()
        redis_status = "reachable"
    except Exception:
        redis_status = "unreachable"
    guard = guardrail_stats()
    if not guard["enabled"]:
        guard_status = "disabled"
    elif guard["loaded"]:
        guard_status = "ready"
    else:
        guard_status = "unavailable" if guard["load_error"] else "not_loaded"
    items.append(
        {
            "name": "guardrails",
            "status": guard_status,
            # Fail closed means every query is refused while the guardrail is down.
            "criticality": "critical" if guard["fail_mode"] == "closed" and guard["enabled"] else "degradable",
            "detail": f"fail mode {guard['fail_mode']}",
        }
    )
    items.extend(
        [
            {"name": "redis", "status": redis_status, "criticality": "degradable"},
            {"name": "tavily", "status": "configured" if os.getenv("TAVILY_API_KEY") else "missing", "criticality": "degradable"},
            {"name": "cohere", "status": "configured" if os.getenv("COHERE_API_KEY") else "missing", "criticality": "optional"},
            {"name": "mlflow", "status": "enabled" if os.getenv("MLFLOW_ENABLED", "false").lower() == "true" else "disabled", "criticality": "optional"},
            {"name": "langsmith", "status": "configured" if os.getenv("LANGCHAIN_API_KEY") else "missing", "criticality": "optional"},
        ]
    )
    return items


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents_endpoint(request: IngestRequest, _: None = Depends(require_admin)):
    """Ingest documents into ChromaDB vector store."""
    if os.getenv("READ_ONLY_KNOWLEDGE_BASE", "false").lower() == "true":
        raise HTTPException(status_code=403, detail="Knowledge base is read-only in this deployment.")
    try:
        count = ingest_documents(_safe_ingest_paths(request.file_paths))
        return IngestResponse(chunks_ingested=count, status="success")
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/upload", response_model=IngestResponse)
async def upload_documents(files: list[UploadFile] = File(...), _: None = Depends(require_admin)):
    """Upload and ingest documents into the local ChromaDB knowledge base."""
    if os.getenv("READ_ONLY_KNOWLEDGE_BASE", "false").lower() == "true":
        raise HTTPException(status_code=403, detail="Knowledge base is read-only in this deployment.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for file in files:
        filename = Path(file.filename or "document.txt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_DOC_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")

        content = await file.read()
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File too large: {filename}")

        target = _unique_upload_path(filename)
        target.write_bytes(content)
        saved_paths.append(str(target))

    try:
        count = ingest_documents(saved_paths)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(chunks_ingested=count, status="success")


@router.get("/documents", response_model=list[DocumentInfo])
async def documents_endpoint():
    return [DocumentInfo(**item) for item in list_documents()]


@router.get("/retrieval/stats", response_model=RetrievalStats)
async def retrieval_stats_endpoint():
    try:
        return RetrievalStats(**collection_stats())
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Vector store unavailable: {exc}") from exc


@router.delete("/documents/{filename}")
async def delete_document_endpoint(filename: str, _: None = Depends(require_admin)):
    if os.getenv("READ_ONLY_KNOWLEDGE_BASE", "false").lower() == "true":
        raise HTTPException(status_code=403, detail="Knowledge base is read-only in this deployment.")
    if not delete_document(filename):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "name": filename}


@router.get("/evaluate", response_model=EvaluationResponse)
async def evaluate_endpoint():
    """Run RAGAS evaluation suite and return scores."""
    scores = run_ragas_evaluation()
    return EvaluationResponse(**scores)


@router.get("/cache/stats", response_model=CacheStats)
async def cache_stats_endpoint():
    """Return Redis cache statistics."""
    return CacheStats(**cache.get_stats())


@router.get("/metrics")
async def metrics_endpoint():
    return {**metrics_summary(), "guardrails": guardrail_stats()}


@router.delete("/metrics")
async def reset_metrics_endpoint(_: None = Depends(require_admin)):
    return {"status": "reset", "metrics": reset_metrics()}


@router.get("/export/{session_id}")
async def export_session(session_id: str, format: str = "json"):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if format == "markdown":
        lines = [f"# {session.get('title', 'Research Session')}", ""]
        for turn in session.get("turns", []):
            response = turn.get("response", {})
            lines.extend([
                f"## {turn.get('query', '')}",
                "",
                response.get("answer", ""),
                "",
                "### Quality",
                "",
                f"- Confidence: {float(response.get('confidence_score', 0.0)):.0%}",
                f"- Source quality: {float(response.get('source_quality', 0.0)):.0%}",
                f"- Query type: {response.get('query_type', 'factual')}",
                f"- Style: {response.get('answer_style', 'concise')}",
                f"- Token estimate: {response.get('cost_estimate', {}).get('approx_total_tokens', 0)}",
                "",
                response.get("confidence_explanation", ""),
                "",
                "### Key Facts",
            ])
            for fact in response.get("key_facts", []):
                lines.append(f"- {fact}")
            if response.get("warnings"):
                lines.extend(["", "### Warnings"])
                for warning in response.get("warnings", []):
                    lines.append(f"- {warning}")
            lines.extend([
                "",
                "### Sources",
            ])
            for citation in response.get("citations", []):
                lines.append(f"- {citation.get('title', citation.get('url', ''))}: {citation.get('url', '')}")
            if response.get("evidence"):
                lines.extend(["", "### Evidence"])
                for source in response.get("evidence", []):
                    lines.append(f"- {source.get('id', '')}: {source.get('excerpt', '')}")
            if response.get("claim_checks"):
                lines.extend(["", "### Claim Checks"])
                for check in response.get("claim_checks", []):
                    lines.append(f"- {check.get('status', '')}: {check.get('claim', '')}")
            lines.append("")
        return {"content": "\n".join(lines), "format": "markdown"}
    return session


@router.get("/sessions", response_model=list[SessionSummary])
async def sessions_endpoint():
    return [SessionSummary(**item) for item in list_sessions()]


@router.get("/sessions/{session_id}", response_model=SessionDetail)
async def session_detail_endpoint(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionDetail(**session)


@router.delete("/sessions/{session_id}")
async def delete_session_endpoint(session_id: str, _: None = Depends(require_admin)):
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "id": session_id}


def _provider_statuses() -> list[dict]:
    checks = [
        ("Groq", "GROQ_API_KEY", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")),
        ("Tavily", "TAVILY_API_KEY", "live web search"),
        ("Cohere", "COHERE_API_KEY", "cross-encoder reranking"),
        ("LangSmith", "LANGCHAIN_API_KEY", os.getenv("LANGCHAIN_PROJECT", "agentic-ai-research-assistant")),
    ]
    providers = []
    for name, env_name, detail in checks:
        value = os.getenv(env_name, "")
        configured = bool(value) and not value.startswith("your_")
        providers.append(
            {
                "name": name,
                "configured": configured,
                "status": "configured" if configured else "missing",
                "detail": detail,
            }
        )

    try:
        cache.client.ping()
        redis_status = "reachable"
        redis_detail = os.getenv("REDIS_URL", "redis://localhost:6379")
    except Exception as exc:
        redis_status = "unreachable"
        redis_detail = str(exc)

    providers.append(
        {
            "name": "Redis",
            "configured": True,
            "status": redis_status,
            "detail": redis_detail,
        }
    )
    return providers


@router.get("/health/providers", response_model=ProviderHealthResponse)
async def provider_health():
    """Return external-provider configuration status without exposing secrets."""
    return ProviderHealthResponse(providers=_provider_statuses())


@router.get("/health/readiness", response_model=ReadinessResponse)
async def readiness_endpoint():
    providers = _provider_statuses()
    retrieval = collection_stats()
    cache_stats = cache.get_stats()
    required = {"Groq", "Tavily", "Redis"}
    ready = all(
        provider["status"] in {"configured", "reachable"}
        for provider in providers
        if provider["name"] in required
    )
    return ReadinessResponse(
        status="ready" if ready else "degraded",
        providers=providers,
        retrieval=RetrievalStats(**retrieval),
        cache=cache_stats,
    )


@router.delete("/cache/clear")
async def clear_cache(_: None = Depends(require_admin)):
    """Clear all entries from Redis semantic cache."""
    try:
        keys = cache.client.keys(f"{cache.cache_prefix}*")
        if keys:
            cache.client.delete(*keys)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
    return {"cleared": len(keys), "status": "success"}
