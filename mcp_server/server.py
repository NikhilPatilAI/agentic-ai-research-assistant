"""Model Context Protocol server for the research assistant.

Tools:
    search_local_corpus  search the local knowledge base (read-only, no LLM call)
    research             run the full agentic pipeline: input guardrail, router, tool-calling
                         research, fact check, bounded rewrite loop, synthesis

Run over stdio (what desktop MCP clients launch):

    python -m mcp_server

The same environment variables as the API apply (AZURE_FOUNDRY_*, PRIMARY_MODEL, TAVILY_API_KEY, VECTOR_BACKEND,
FAISS_PERSIST_DIR, RETRIEVAL_MODE, RERANKER, GUARDRAILS_*). Built on the official Python MCP SDK
(mcp 2.x, where FastMCP is called MCPServer).
"""

from __future__ import annotations

from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

INSTRUCTIONS = (
    "Use search_local_corpus for quick lookups in the local Wikipedia-based knowledge base. "
    "Use research for a full cited answer; it may search the web and can answer \"I don't know\"."
)


class CorpusHit(BaseModel):
    id: str
    title: str
    source: str
    score: float
    content: str


class CorpusSearchResult(BaseModel):
    query: str
    mode: str
    reranker: str
    hits: list[CorpusHit]


class ResearchResult(BaseModel):
    answer: str
    answer_refused: bool
    citations: list[str]
    route: str
    route_reason: str
    loop_count: int
    factcheck_verdict: str
    tool_calls: list[dict] = Field(default_factory=list)
    latency_ms: float


def build_server() -> MCPServer:
    server = MCPServer(name="agentic-research-assistant", instructions=INSTRUCTIONS)

    @server.tool(
        name="search_local_corpus",
        description="Search the local knowledge base (about 15,000 English Wikipedia articles, 2022 snapshot, plus uploaded documents). Returns the top matching chunks.",
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )
    def search_local_corpus(query: str, k: int = 5) -> CorpusSearchResult:
        from retrieval.search import search_local_corpus as search

        if not query.strip():
            raise ValueError("query must not be empty")
        chunks, info = search(query.strip(), k=max(1, min(int(k), 20)))
        hits = [
            CorpusHit(
                id=str(chunk.get("id", "")),
                title=str(chunk.get("metadata", {}).get("title", "")),
                source=str(chunk.get("metadata", {}).get("source", "")),
                score=float(chunk.get("rerank_score", chunk.get("similarity_score", 0.0)) or 0.0),
                content=str(chunk.get("content", ""))[:1200],
            )
            for chunk in chunks
        ]
        return CorpusSearchResult(query=query, mode=info["mode"], reranker=info["reranker"], hits=hits)

    @server.tool(
        name="research",
        description="Answer a research question with citations. Runs the input safety check, then routes, searches (web and/or local), fact-checks and may retry with a rewritten query. May answer \"I don't know\".",
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    )
    async def research(
        question: str,
        include_web_search: bool = True,
        answer_style: Literal["concise", "detailed", "bullets", "report"] = "concise",
    ) -> ResearchResult:
        from core.graph import run_pipeline
        from core.guardrails import check_input

        verdict = await check_input(question)
        if not verdict.allowed:
            raise ValueError(verdict.reason or "The request was blocked by the input safety check.")
        state = await run_pipeline(question, answer_style=answer_style, include_web_search=include_web_search)
        return ResearchResult(
            answer=state.get("final_answer", ""),
            answer_refused=bool(state.get("answer_refused", False)),
            citations=[str(item) for item in state.get("citations", [])],
            route=state.get("route", ""),
            route_reason=state.get("route_reason", ""),
            loop_count=int(state.get("loop_count", 0)),
            factcheck_verdict=state.get("factcheck_verdict", ""),
            tool_calls=list(state.get("tool_calls") or []),
            latency_ms=float(state.get("latency_ms", 0.0)),
        )

    return server


def main() -> None:
    load_dotenv()
    build_server().run("stdio")
