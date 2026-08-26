"""
FastAPI application entrypoint.
"""

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.middleware import configure_middleware
from api.routes import dependency_health, router
from core.logging import configure_logging

load_dotenv()
configure_logging()

app = FastAPI(
    title="Agentic AI Research Assistant",
    description="Multi-Agent RAG system with LangGraph, ChromaDB, Tavily, RAGAS, Redis, LangSmith",
    version="1.0.0",
)

configure_middleware(app)
app.include_router(router, prefix="/api/v1")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "agents": ["research", "retrieval", "factcheck", "synthesis"],
        "features": [
            "web_search",
            "vector_db",
            "reranking",
            "caching",
            "guardrails",
            "evaluation",
        ],
    }


@app.get("/health/live")
async def liveness_check():
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness_check():
    dependencies = dependency_health()
    unavailable = {"missing", "unreachable", "invalid_model"}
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
