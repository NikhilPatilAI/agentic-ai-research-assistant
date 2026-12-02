"""LangGraph orchestration.

Two graphs share one state schema:

* ``agentic`` (default): router -> tool-calling research -> structured fact check, with a
  bounded rewrite-and-retrieve loop, then synthesis or an "I don't know" answer.
* ``linear`` (the original pipeline, kept for the ablation): parallel web and local evidence
  -> fact check -> synthesis, always in that order.

Choose with GRAPH_MODE=agentic|linear or the ``graph_mode`` argument.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agents.agentic import (
    decide_after_factcheck,
    max_loops_from_env,
    refusal_text,
    run_refusal,
    run_rewrite,
    run_router,
    run_structured_factcheck,
    run_tool_research,
)
from agents.factcheck_agent import run_factcheck_agent
from agents.research_agent import run_research_agent
from agents.retrieval_agent import run_retrieval_agent
from agents.synthesis_agent import run_synthesis_agent
from core.model_provider import get_model_provider, has_model_credentials
from core.state import AgentState
from core.source_utils import classify_query, plan_subquestions
from evaluation.call_counter import external_calls


GRAPH_MODES = ("agentic", "linear")
RECURSION_LIMIT = 40


def graph_mode_from_env() -> str:
    mode = os.getenv("GRAPH_MODE", "agentic").strip().casefold()
    if mode not in GRAPH_MODES:
        raise ValueError("GRAPH_MODE must be 'agentic' or 'linear'")
    return mode


def initial_state(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
    graph_mode: str = "agentic",
) -> AgentState:
    query_type = classify_query(query)
    return {
        "graph_mode": graph_mode,
        "route": "",
        "route_reason": "",
        "search_query": query,
        "tool_calls": [],
        "loop_count": 0,
        "max_loops": max_loops_from_env(),
        "factcheck_verdict": "",
        "factcheck_missing": "",
        "answer_refused": False,
        "llm_calls": {},
        "retrieval_mode": os.getenv("RETRIEVAL_MODE", "dense"),
        "reranker": os.getenv("RERANKER", "none"),
        "query": query,
        "web_results": [],
        "retrieved_chunks": [],
        "is_grounded": False,
        "grounding_sources": [],
        "final_answer": "",
        "citations": [],
        "confidence_score": 0.0,
        "key_facts": [],
        "follow_up_questions": [],
        "subquestions": plan_subquestions(query, query_type),
        "evidence": [],
        "warnings": [],
        "agent_timings": {},
        "agent_statuses": {},
        "agent_errors": {},
        "messages": [],
        "query_type": query_type,
        "answer_style": answer_style,
        "source_quality": 0.0,
        "cache_hit": False,
        "total_tokens_used": 0,
        "latency_ms": 0.0,
        "retrieval_attempts": 0,
        "include_web_search": include_web_search,
        "include_vector_search": include_vector_search,
        "timings": {},
    }


async def _call_agent(fn, state: AgentState) -> AgentState:
    isolated = dict(state)
    isolated["warnings"] = list(state.get("warnings", []))
    if inspect.iscoroutinefunction(fn):
        return await fn(isolated)
    return await asyncio.to_thread(fn, isolated)


async def gather_evidence(
    state: AgentState,
    *,
    research_fn: Callable[[AgentState], AgentState | Awaitable[AgentState]] = run_research_agent,
    retrieval_fn: Callable[[AgentState], AgentState | Awaitable[AgentState]] = run_retrieval_agent,
) -> AgentState:
    """Run independent web and local retrieval concurrently and merge results."""
    started = time.perf_counter()

    async def measured(name: str, fn):
        stage_started = time.perf_counter()
        try:
            value = await _call_agent(fn, state)
            return name, value, "complete", (time.perf_counter() - stage_started) * 1000, None
        except Exception as exc:
            return name, state, "error", (time.perf_counter() - stage_started) * 1000, exc

    web, local = await asyncio.gather(
        measured("research", research_fn), measured("retrieval", retrieval_fn)
    )
    merged = dict(state)
    merged["warnings"] = list(state.get("warnings", []))
    merged["agent_timings"] = dict(state.get("agent_timings", {}))
    merged["agent_statuses"] = dict(state.get("agent_statuses", {}))
    merged["agent_errors"] = dict(state.get("agent_errors", {}))
    for name, result, status, elapsed_ms, error in (web, local):
        merged["agent_timings"][name] = round(elapsed_ms, 2)
        merged["agent_statuses"][name] = status
        if name == "research":
            merged["web_results"] = result.get("web_results", [])
            merged["source_quality"] = result.get("source_quality", merged.get("source_quality", 0.0))
        else:
            merged["retrieved_chunks"] = result.get("retrieved_chunks", [])
            merged["retrieval_attempts"] = result.get("retrieval_attempts", 1)
        for warning in result.get("warnings", []):
            if warning not in merged["warnings"]:
                merged["warnings"].append(warning)
        merged.setdefault("timings", {}).update(result.get("timings", {}))
        if error:
            message = f"{type(error).__name__}: {error}"
            merged["agent_errors"][name] = message
            merged["warnings"].append(f"{name} agent failed: {message}")
    merged.setdefault("timings", {})["parallel_evidence_ms"] = round(
        (time.perf_counter() - started) * 1000, 2
    )
    return merged


def timed_node(name: str, fn):
    def node(state: AgentState) -> AgentState:
        started = time.perf_counter()
        status = "complete"
        try:
            result = fn(dict(state))
        except Exception as exc:
            result = dict(state)
            status = "error"
            result.setdefault("warnings", []).append(f"{name} agent failed: {type(exc).__name__}: {exc}")
            result.setdefault("agent_errors", {})[name] = f"{type(exc).__name__}: {exc}"
            if name == "synthesis":
                result.setdefault("final_answer", "The pipeline could not synthesize an answer.")
                result["confidence_score"] = 0.0
        timings = result.setdefault("agent_timings", {})
        timings[name] = round(timings.get(name, 0.0) + (time.perf_counter() - started) * 1000, 2)
        result.setdefault("agent_statuses", {})[name] = status
        return result
    return node


def build_linear_graph():
    """The original fixed pipeline (ablation A): evidence -> fact check -> synthesis."""
    workflow = StateGraph(AgentState)
    workflow.add_node("parallel_evidence", gather_evidence)
    workflow.add_node("factcheck", timed_node("factcheck", run_factcheck_agent))
    workflow.add_node("synthesis", timed_node("synthesis", run_synthesis_agent))
    workflow.set_entry_point("parallel_evidence")
    workflow.add_edge("parallel_evidence", "factcheck")
    workflow.add_edge("factcheck", "synthesis")
    workflow.add_edge("synthesis", END)
    return workflow.compile()


build_graph = build_linear_graph  # backward-compatible name


def _agentic_synthesis(state: AgentState) -> AgentState:
    if has_model_credentials():
        calls = dict(state.get("llm_calls") or {})
        calls["synthesis"] = calls.get("synthesis", 0) + 1
        state["llm_calls"] = calls
    if state.get("factcheck_verdict") == "contradicted":
        state.setdefault("warnings", []).append("Sources disagree on this question; the answer reports the conflict.")
    return run_synthesis_agent(state)


def build_agent_graph(stop_before_answer: bool = False):
    """Router, tool-calling research and a bounded self-correction loop.

    With ``stop_before_answer`` the graph ends where synthesis or refusal would start, so the
    streaming endpoint can stream the answer itself.
    """
    workflow = StateGraph(AgentState)
    workflow.add_node("router", timed_node("router", run_router))
    workflow.add_node("research", timed_node("research", run_tool_research))
    workflow.add_node("factcheck", timed_node("factcheck", run_structured_factcheck))
    workflow.add_node("rewrite", timed_node("rewrite", run_rewrite))
    workflow.set_entry_point("router")
    workflow.add_edge("router", "research")
    workflow.add_edge("research", "factcheck")
    workflow.add_edge("rewrite", "research")
    if stop_before_answer:
        workflow.add_conditional_edges(
            "factcheck", decide_after_factcheck, {"rewrite": "rewrite", "synthesis": END, "refuse": END}
        )
    else:
        workflow.add_node("synthesis", timed_node("synthesis", _agentic_synthesis))
        workflow.add_node("refuse", timed_node("refuse", run_refusal))
        workflow.add_conditional_edges(
            "factcheck", decide_after_factcheck, {"rewrite": "rewrite", "synthesis": "synthesis", "refuse": "refuse"}
        )
        workflow.add_edge("synthesis", END)
        workflow.add_edge("refuse", END)
    return workflow.compile()


_compiled: dict[str, object] = {}


def get_graph(name: str):
    if name not in _compiled:
        builders = {
            "linear": build_linear_graph,
            "agentic": build_agent_graph,
            "agentic_evidence": lambda: build_agent_graph(stop_before_answer=True),
        }
        _compiled[name] = builders[name]()
    return _compiled[name]


graph = get_graph("linear")  # backward-compatible module attribute


async def run_pipeline(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
    graph_mode: str | None = None,
) -> AgentState:
    mode = graph_mode or graph_mode_from_env()
    started = time.perf_counter()
    state = initial_state(query, answer_style, include_web_search, include_vector_search, mode)
    result = await get_graph(mode).ainvoke(state, config={"recursion_limit": RECURSION_LIMIT})
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    result.setdefault("timings", {})["total_request_ms"] = result["latency_ms"]
    return result


def _stream_messages(state: AgentState):
    from agents.synthesis_agent import _sources_as_text

    sources = _sources_as_text(state)[:16000]
    return [
        SystemMessage(content="Answer using only the supplied evidence. Cite factual claims as [Source N]."),
        HumanMessage(
            content=(
                f"Question: {state['query']}\nAnswer style: {state.get('answer_style', 'concise')}\n"
                f"Evidence:\n{sources}\n\nReturn the answer text directly, not JSON."
            )
        ),
    ]


def _stage_event(node: str, state: AgentState) -> dict:
    event = {
        "type": "stage",
        "stage": node,
        "status": state.get("agent_statuses", {}).get(node, "complete"),
        "latency_ms": state.get("agent_timings", {}).get(node, 0.0),
    }
    if node == "router":
        event.update(route=state.get("route"), reason=state.get("route_reason"))
    elif node == "research":
        event.update(tool_calls=len(state.get("tool_calls") or []), loop=state.get("loop_count", 0))
    elif node == "factcheck":
        event.update(verdict=state.get("factcheck_verdict"))
    elif node == "rewrite":
        event.update(query=state.get("search_query"), loop=state.get("loop_count", 0))
    return event


async def stream_pipeline(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
    *,
    provider=None,
    evidence_fn=None,
    graph_mode: str | None = None,
) -> AsyncIterator[dict]:
    """Yield stage events as each step finishes, then real provider token deltas.

    Passing ``evidence_fn`` selects the linear path with that evidence function.
    """
    started = time.perf_counter()
    mode = graph_mode or ("linear" if evidence_fn is not None else graph_mode_from_env())
    state = initial_state(query, answer_style, include_web_search, include_vector_search, mode)
    if mode == "agentic":
        yield {"type": "stage", "stage": "router", "status": "started"}
        async for update in get_graph("agentic_evidence").astream(
            state, stream_mode="updates", config={"recursion_limit": RECURSION_LIMIT}
        ):
            for node, output in update.items():
                if isinstance(output, dict):
                    state.update(output)
                yield _stage_event(node, state)
        if decide_after_factcheck(state) == "refuse":
            state = run_refusal(state)
            answer = refusal_text(state)
            state["final_answer"] = answer
            yield {"type": "token", "delta": answer}
            completed_at = time.perf_counter()
            state["latency_ms"] = round((completed_at - started) * 1000, 2)
            timings = state.setdefault("timings", {})
            timings.update(
                {"time_to_first_token_ms": state["latency_ms"], "total_request_ms": state["latency_ms"]}
            )
            yield {"type": "complete", "answer": answer, "state": state, "timings": timings}
            return
        if state.get("factcheck_verdict") == "contradicted":
            state.setdefault("warnings", []).append("Sources disagree on this question; the answer reports the conflict.")
    else:
        evidence_fn = evidence_fn or gather_evidence
        yield {"type": "stage", "stage": "retrieval", "status": "started"}
        state = await evidence_fn(state)
        yield {
            "type": "stage",
            "stage": "retrieval",
            "status": "complete",
            "latency_ms": state.get("timings", {}).get("parallel_evidence_ms", 0.0),
        }
        fact_started = time.perf_counter()
        state = await asyncio.to_thread(run_factcheck_agent, state)
        state.setdefault("agent_timings", {})["factcheck"] = round((time.perf_counter() - fact_started) * 1000, 2)
    yield {"type": "stage", "stage": "synthesis", "status": "started"}
    provider = provider or get_model_provider("synthesis")
    if mode == "agentic":
        calls = dict(state.get("llm_calls") or {})
        calls["synthesis"] = calls.get("synthesis", 0) + 1
        state["llm_calls"] = calls
    first_token_at = None
    synthesis_started = time.perf_counter()
    chunks: list[str] = []
    external_calls.increment("llm", model=getattr(provider, "model", "unknown"))
    async for delta in provider.astream(_stream_messages(state)):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        chunks.append(delta)
        yield {"type": "token", "delta": delta}
    answer = "".join(chunks)
    completed_at = time.perf_counter()
    state["final_answer"] = answer
    state["citations"] = state.get("grounding_sources", [])
    state["latency_ms"] = round((completed_at - started) * 1000, 2)
    timings = state.setdefault("timings", {})
    timings.update(
        {
            "synthesis_ttft_ms": round(((first_token_at or completed_at) - synthesis_started) * 1000, 2),
            "synthesis_total_ms": round((completed_at - synthesis_started) * 1000, 2),
            "time_to_first_token_ms": round(((first_token_at or completed_at) - started) * 1000, 2),
            "total_request_ms": state["latency_ms"],
        }
    )
    yield {"type": "complete", "answer": answer, "state": state, "timings": timings}
