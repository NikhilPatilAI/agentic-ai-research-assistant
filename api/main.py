"""
FastAPI application entrypoint.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.middleware import configure_middleware
from api.routes import dependency_health, router
from core.guardrails import guardrails_enabled, load_guardrails
from core.logging import configure_logging

load_dotenv()
configure_logging()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Build the guardrail rails once, before the first request. A failure is logged and
    # counted; requests are then handled by GUARDRAILS_FAIL_MODE and readiness reports it.
    if guardrails_enabled():
        try:
            await asyncio.to_thread(load_guardrails)
        except Exception:
            logging.getLogger("guardrails").exception("guardrails unavailable at startup")
    yield


app = FastAPI(
    title="Agentic AI Research Assistant",
    description="Research assistant: LangGraph pipeline, web and local retrieval, Redis cache, NeMo input guardrails",
    version="1.1.0",
    lifespan=lifespan,
)

configure_middleware(app)
app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health_check():
    """Liveness plus what is actually switched on in this process (no secrets)."""
    return {
        "status": "healthy",
        "graph_mode": os.getenv("GRAPH_MODE", "agentic"),
        "pipeline_steps": (
            ["router", "research", "factcheck", "rewrite (loop)", "synthesis or refusal"]
            if os.getenv("GRAPH_MODE", "agentic") == "agentic"
            else ["research", "retrieval", "factcheck", "synthesis"]
        ),
        "features": {
            "web_search": bool(os.getenv("TAVILY_API_KEY")),
            "vector_backend": os.getenv("VECTOR_BACKEND", "faiss").lower(),
            "reranking_cohere": bool(os.getenv("COHERE_API_KEY"))
            and os.getenv("RERANK_POLICY", "auto").lower() != "never",
            "semantic_cache": True,
            "input_guardrails": guardrails_enabled(),
        },
    }


@app.get("/health/live")
async def liveness_check():
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness_check():
    dependencies = dependency_health()
    unavailable = {"missing", "unreachable", "invalid_model", "unavailable"}
    ready = all(
        item["status"] not in unavailable
        for item in dependencies
        if item["criticality"] == "critical"
    )
    body = {"status": "ready" if ready else "not_ready", "dependencies": dependencies}
    return JSONResponse(status_code=200 if ready else 503, content=body)


app.mount("/", StaticFiles(directory="ui", html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", 8000)),
        reload=True,
    )
