"""Agentic graph: routing, tool-call parsing, bounded self-correction loop, refusal, streaming."""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

import agents.agentic as agentic
import agents.tools as tools
import retrieval.search as search
from agents.agentic import EvidenceVerdict, QueryRewrite, RouteDecision


class _Queue:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def invoke(self, messages):
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


class FakeProvider:
    """Stands in for every role. Records what the graph asked of it."""

    model = "fake-model"

    def __init__(self, route="web_and_local", tool_calls=None, verdicts=("sufficient",), rewrites=("rewritten query",)):
        self.route = RouteDecision(route=route, reason="test")
        self.tool_replies = [AIMessage(content="", tool_calls=calls) for calls in (tool_calls or [[]])]
        self.verdicts = _Queue([EvidenceVerdict(verdict=v, confidence=0.9, missing="the year") for v in verdicts])
        self.rewrites = _Queue([QueryRewrite(query=q, reason="test") for q in rewrites])
        self.bound_tools = []
        self.structured = []

    def with_structured_output(self, schema):
        self.structured.append(schema.__name__)
        if schema is RouteDecision:
            return _Queue([self.route])
        if schema is EvidenceVerdict:
            return self.verdicts
        return self.rewrites

    def bind_tools(self, bound):
        self.bound_tools.append(sorted(tool.name for tool in bound))
        return _Queue(self.tool_replies)

    def invoke(self, messages, **kwargs):  # synthesis
        return AIMessage(content=json.dumps({"answer": "Synthesised answer [Source 1].", "citations": [], "confidence_score": 0.8}))


def _call(name, query, call_id="c1"):
    return {"name": name, "args": {"query": query}, "id": call_id, "type": "tool_call"}


@pytest.fixture
def wired(monkeypatch):
    """Route every model call to one FakeProvider and stub both tools."""
    executed = []

    def fake_web(query, max_results=None):
        executed.append(("web_search", query))
        return [{"title": f"web:{query}", "url": f"https://example.com/{len(executed)}", "content": "web evidence", "source_type": "web"}]

    def fake_local(query, k=5, **kwargs):
        executed.append(("search_local_corpus", query))
        return [{"id": f"chunk-{len(executed)}", "content": "local evidence", "metadata": {"source": "wiki"}}], {"reranker_applied": False}

    monkeypatch.setattr(tools, "web_search", fake_web)
    monkeypatch.setattr(search, "search_local_corpus", fake_local)
    monkeypatch.setattr(agentic, "has_model_credentials", lambda: True)
    import agents.synthesis_agent as synthesis
    import core.graph as graph

    monkeypatch.setattr(synthesis, "has_model_credentials", lambda: True)
    monkeypatch.setattr(graph, "has_model_credentials", lambda: True)
    monkeypatch.delenv("AGENT_MAX_LOOPS", raising=False)

    def install(provider):
        monkeypatch.setattr(agentic, "get_model_provider", lambda role: provider)
        monkeypatch.setattr(synthesis, "get_model_provider", lambda role: provider)
        return provider

    install.executed = executed
    return install


def _run(query="Who won the 2026 World Cup?", **kwargs):
    from core.graph import run_pipeline

    return asyncio.run(run_pipeline(query, graph_mode="agentic", **kwargs))


def test_sufficient_evidence_goes_straight_to_synthesis_and_records_tool_calls(wired):
    provider = wired(FakeProvider(tool_calls=[[_call("web_search", "world cup 2026 final"), _call("search_local_corpus", "FIFA World Cup", "c2")]]))
    state = _run()
    assert state["route"] == "web_and_local"
    assert provider.bound_tools == [["search_local_corpus", "web_search"]]
    assert [(c["name"], c["args"]["query"], c["planned_by"]) for c in state["tool_calls"]] == [
        ("web_search", "world cup 2026 final", "model"),
        ("search_local_corpus", "FIFA World Cup", "model"),
    ]
    assert sorted(wired.executed) == [("search_local_corpus", "FIFA World Cup"), ("web_search", "world cup 2026 final")]
    assert state["loop_count"] == 0 and state["factcheck_verdict"] == "sufficient"
    assert state["final_answer"].startswith("Synthesised answer") and not state["answer_refused"]
    assert state["llm_calls"] == {"router": 1, "research": 1, "factcheck": 1, "synthesis": 1}
    assert "router_ms" in state["timings"] and "research_ms" in state["timings"]  # timings survive the graph


def test_insufficient_evidence_loops_at_most_twice_then_says_i_dont_know(wired):
    provider = wired(
        FakeProvider(
            tool_calls=[[_call("search_local_corpus", "q0")], [_call("search_local_corpus", "q1")], [_call("search_local_corpus", "q2")]],
            verdicts=("insufficient",),
            rewrites=("first rewrite", "second rewrite"),
        )
    )
    state = _run()
    assert state["loop_count"] == 2
    assert state["answer_refused"] is True
    assert state["final_answer"].startswith("I don't know.")
    assert state["llm_calls"] == {"router": 1, "research": 3, "factcheck": 3, "rewrite": 2}
    assert [c["loop"] for c in state["tool_calls"]] == [0, 1, 2]
    assert provider.structured.count("QueryRewrite") == 2


def test_loop_limit_comes_from_the_environment(wired, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_LOOPS", "0")
    wired(FakeProvider(tool_calls=[[_call("search_local_corpus", "q0")]], verdicts=("insufficient",)))
    state = _run()
    assert state["loop_count"] == 0 and state["answer_refused"] is True


def test_still_contradicted_after_the_last_loop_answers_with_a_warning(wired):
    wired(FakeProvider(tool_calls=[[_call("web_search", "q")]], verdicts=("contradicted",)))
    state = _run()
    assert state["loop_count"] == 2 and not state["answer_refused"]
    assert any("disagree" in warning for warning in state["warnings"])


def test_local_only_route_binds_only_the_local_tool_and_rejects_web_calls(wired):
    provider = wired(FakeProvider(route="local_only", tool_calls=[[_call("web_search", "should not run"), _call("search_local_corpus", "ok", "c2")]]))
    state = _run("What is the capital of Australia?")
    assert provider.bound_tools == [["search_local_corpus"]]
    web = next(c for c in state["tool_calls"] if c["name"] == "web_search")
    assert "not available" in web["error"]
    assert wired.executed == [("search_local_corpus", "ok")]


def test_malformed_tool_arguments_are_recorded_not_raised(wired):
    bad = {"name": "search_local_corpus", "args": {"q": "wrong key"}, "id": "c1", "type": "tool_call"}
    wired(FakeProvider(tool_calls=[[bad, _call("search_local_corpus", "good", "c2")]]))
    state = _run()
    errors = [c["error"] for c in state["tool_calls"] if c["error"]]
    assert errors and "query" in errors[0]
    assert wired.executed == [("search_local_corpus", "good")]


def test_model_that_calls_no_tool_falls_back_to_searching_with_the_question(wired):
    wired(FakeProvider(tool_calls=[[]]))
    state = _run("Who won the 2026 World Cup?")
    assert {c["planned_by"] for c in state["tool_calls"]} == {"fallback: model made no tool call"}
    assert sorted(name for name, _ in wired.executed) == ["search_local_corpus", "web_search"]


def test_web_disabled_skips_the_router_model(wired):
    provider = wired(FakeProvider(tool_calls=[[_call("search_local_corpus", "q")]]))
    state = _run(include_web_search=False)
    assert state["route"] == "local_only" and "disabled" in state["route_reason"]
    assert "RouteDecision" not in provider.structured
    assert "router" not in state["llm_calls"]


def test_streaming_emits_each_stage_before_the_refusal_text(wired):
    from core.graph import stream_pipeline

    wired(FakeProvider(tool_calls=[[_call("search_local_corpus", "q")]], verdicts=("insufficient",)))

    async def collect():
        return [event async for event in stream_pipeline("Unanswerable question?", graph_mode="agentic")]

    events = asyncio.run(collect())
    stages = [event["stage"] for event in events if event["type"] == "stage" and event.get("status") != "started"]
    assert stages[:3] == ["router", "research", "factcheck"]
    assert stages.count("rewrite") == 2
    token = next(event for event in events if event["type"] == "token")
    assert token["delta"].startswith("I don't know.")
    assert events[-1]["type"] == "complete" and events[-1]["state"]["answer_refused"] is True


def test_api_response_exposes_route_tool_calls_and_loops(wired, monkeypatch):
    from fastapi.testclient import TestClient

    import api.routes as routes
    from api.main import app
    from core.guardrails import GuardrailVerdict

    wired(FakeProvider(tool_calls=[[_call("search_local_corpus", "q")]], verdicts=("insufficient", "sufficient")))

    async def allow(query):
        return GuardrailVerdict(True, "passed", None, 1.0, "closed")

    monkeypatch.setattr(routes, "check_input", allow)
    monkeypatch.setattr(routes.cache, "get", lambda key: None)
    monkeypatch.setattr(routes.cache, "set", lambda key, value: None)
    monkeypatch.setattr(routes, "add_turn", lambda *args: None)
    monkeypatch.setattr(routes, "record_query", lambda *args: None)
    monkeypatch.setenv("GRAPH_MODE", "agentic")
    body = TestClient(app).post("/api/v1/query", json={"query": "A sufficiently long research question?"}).json()
    assert body["graph_mode"] == "agentic" and body["route"] == "web_and_local"
    assert body["loop_count"] == 1 and body["factcheck_verdict"] == "sufficient"
    assert body["tool_calls"][0]["name"] == "search_local_corpus"
    assert body["llm_calls"]["rewrite"] == 1
    assert [step["name"] for step in body["agent_steps"]][:3] == ["Router", "Research", "Factcheck"]
