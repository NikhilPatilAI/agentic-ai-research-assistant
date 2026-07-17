"""
FastAPI application entrypoint.
"""

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from api.middleware import configure_middleware
from api.routes import router

load_dotenv()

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


app.mount("/", StaticFiles(directory="ui", html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=int(os.getenv("APP_PORT", 8000)),
        reload=True,
    )
