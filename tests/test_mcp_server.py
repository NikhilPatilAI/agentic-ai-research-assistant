"""MCP server: tool discovery and calls over the real protocol, in-process."""

import asyncio

import pytest
from mcp import Client

from core.guardrails import GuardrailVerdict
from mcp_server.server import build_server


def _run(coro):
    return asyncio.run(coro)


def test_server_lists_both_tools_with_schemas():
    async def go():
        async with Client(build_server()) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in _run(go())}
    assert set(tools) == {"search_local_corpus", "research"}
    assert "query" in tools["search_local_corpus"].input_schema["properties"]
    assert "question" in tools["research"].input_schema["properties"]
    assert tools["search_local_corpus"].annotations.read_only_hint is True


def test_search_local_corpus_returns_structured_hits(monkeypatch):
    import retrieval.search as search

    def fake(query, k=5, **kwargs):
        chunk = {"id": "c1", "content": "Canberra is the capital.", "metadata": {"title": "Canberra", "source": "wiki"}, "similarity_score": 0.8}
        return [chunk], {"mode": "hybrid", "reranker": "none"}

    monkeypatch.setattr(search, "search_local_corpus", fake)

    async def go():
        async with Client(build_server()) as client:
            return await client.call_tool("search_local_corpus", {"query": "capital of Australia", "k": 3})

    result = _run(go())
    assert not result.is_error
    assert result.structured_content["hits"][0]["title"] == "Canberra"
    assert result.structured_content["mode"] == "hybrid"


@pytest.mark.parametrize("allowed", [True, False])
def test_research_runs_the_guardrail_before_the_pipeline(monkeypatch, allowed):
    import core.graph as graph
    import core.guardrails as guardrails

    calls = []

    async def fake_check(question):
        return GuardrailVerdict(allowed, "passed" if allowed else "blocked", None if allowed else "blocked by input check", 1.0, "closed")

    async def fake_pipeline(question, **kwargs):
        calls.append(question)
        return {"final_answer": "Canberra.", "citations": ["wiki"], "route": "local_only", "route_reason": "stable fact",
                "loop_count": 0, "factcheck_verdict": "sufficient", "tool_calls": [], "latency_ms": 5.0}

    monkeypatch.setattr(guardrails, "check_input", fake_check)
    monkeypatch.setattr(graph, "run_pipeline", fake_pipeline)

    async def go():
        async with Client(build_server()) as client:
            return await client.call_tool("research", {"question": "What is the capital of Australia?"})

    result = _run(go())
    if allowed:
        assert not result.is_error and result.structured_content["answer"] == "Canberra."
        assert calls == ["What is the capital of Australia?"]
    else:
        assert result.is_error and calls == []
