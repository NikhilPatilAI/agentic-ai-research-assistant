"""LangGraph orchestration with concurrent web/local evidence collection."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agents.factcheck_agent import run_factcheck_agent
from agents.research_agent import run_research_agent
from agents.retrieval_agent import run_retrieval_agent
from agents.synthesis_agent import run_synthesis_agent
from core.model_provider import get_model_provider
from core.state import AgentState
from core.source_utils import classify_query, plan_subquestions
from evaluation.call_counter import external_calls


def initial_state(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
) -> AgentState:
    query_type = classify_query(query)
    return {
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
        result.setdefault("agent_timings", {})[name] = round((time.perf_counter() - started) * 1000, 2)
        result.setdefault("agent_statuses", {})[name] = status
        return result
    return node


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("parallel_evidence", gather_evidence)
    workflow.add_node("factcheck", timed_node("factcheck", run_factcheck_agent))
    workflow.add_node("synthesis", timed_node("synthesis", run_synthesis_agent))
    workflow.set_entry_point("parallel_evidence")
    workflow.add_edge("parallel_evidence", "factcheck")
    workflow.add_edge("factcheck", "synthesis")
    workflow.add_edge("synthesis", END)
    return workflow.compile()


graph = build_graph()


async def run_pipeline(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
) -> AgentState:
    started = time.perf_counter()
    result = await graph.ainvoke(initial_state(query, answer_style, include_web_search, include_vector_search))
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


async def stream_pipeline(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
    *,
    provider=None,
    evidence_fn=gather_evidence,
) -> AsyncIterator[dict]:
    """Yield real provider deltas; completion is unavailable until streaming ends."""
    started = time.perf_counter()
    state = initial_state(query, answer_style, include_web_search, include_vector_search)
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
