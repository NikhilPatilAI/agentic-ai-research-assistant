"""Agentic nodes: router, tool-calling research, structured fact check, query rewrite, refusal.

Flow (see core/graph.py):

    router -> research -> factcheck -+-> synthesis            (evidence is sufficient)
                ^                    +-> rewrite -> research   (insufficient or contradicted, loops left)
                |____________________|
                                     +-> refuse               (still insufficient after the last loop)
                                     +-> synthesis + warning  (still contradicted after the last loop)

Each LLM step uses function calling (structured output or tool calls) and has a deterministic
fallback, so a provider failure degrades the answer instead of crashing the graph.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.factcheck_agent import _collect_sources, _source_text
from agents.tools import LOCAL_SEARCH, WEB_SEARCH, execute_tool_call, local_search_tool, web_search_tool
from core.model_provider import get_model_provider, has_model_credentials
from core.state import AgentState
from evaluation.call_counter import external_calls

MAX_WEB_RESULTS = 5
MAX_LOCAL_CHUNKS = 8
MAX_TOOL_CALLS_PER_PASS = 4
REFUSAL_PREFIX = "I don't know."


# ---------------------------------------------------------------------------
# Structured outputs
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    route: Literal["local_only", "web_and_local"] = Field(
        description=(
            "local_only when stable encyclopedic knowledge (a 2022 Wikipedia snapshot) is enough; "
            "web_and_local when the question needs current, recent, or post-2022 information"
        )
    )
    reason: str = Field(description="One short sentence explaining the choice")


class EvidenceVerdict(BaseModel):
    verdict: Literal["sufficient", "insufficient", "contradicted"] = Field(
        description=(
            "sufficient: the sources directly answer the question; insufficient: they do not; "
            "contradicted: sources disagree on the answer"
        )
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the verdict, 0 to 1")
    missing: str = Field(default="", description="What information is missing or conflicting; empty if sufficient")
    supporting_sources: list[str] = Field(
        default_factory=list, description="Labels of the sources that support the answer, such as 'Web 1' or 'Doc 2'"
    )


class QueryRewrite(BaseModel):
    query: str = Field(description="A new search query, different from every previous query")
    reason: str = Field(description="One short sentence: what this query looks for")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_llm(state: AgentState, node: str) -> None:
    calls = dict(state.get("llm_calls") or {})
    calls[node] = calls.get(node, 0) + 1
    state["llm_calls"] = calls


def _warn(state: AgentState, node: str, exc: Exception) -> None:
    message = f"{type(exc).__name__}: {exc}"
    state.setdefault("agent_errors", {})[node] = message[:300]
    state.setdefault("warnings", []).append(f"{node} model call failed; a deterministic fallback was used.")


def _timing(state: AgentState, key: str, started: float) -> None:
    timings = dict(state.get("timings") or {})
    timings[key] = round(timings.get(key, 0.0) + (time.perf_counter() - started) * 1000, 2)
    state["timings"] = timings


def _allowed_tools(state: AgentState) -> set[str]:
    allowed = {LOCAL_SEARCH} if state.get("route") == "local_only" else {WEB_SEARCH, LOCAL_SEARCH}
    if not state.get("include_web_search", True):
        allowed.discard(WEB_SEARCH)
    if not state.get("include_vector_search", True):
        allowed.discard(LOCAL_SEARCH)
    return allowed


def _merge(existing: list[dict], new: list[dict], key, cap: int) -> list[dict]:
    seen = {key(item) for item in existing}
    merged = list(existing)
    for item in new:
        identity = key(item)
        if identity and identity not in seen:
            seen.add(identity)
            merged.append(item)
    return merged[:cap]


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

ROUTER_PROMPT = (
    "You route questions for a research assistant. It has a local knowledge base of about "
    "15,000 English Wikipedia articles from a 2022 snapshot, and a live web search tool. "
    "Choose local_only when the local encyclopedia can answer; choose web_and_local when the "
    "question needs current or recent information, or covers a topic unlikely to be in it."
)


def run_router(state: AgentState, provider=None) -> AgentState:
    started = time.perf_counter()
    if not state.get("include_web_search", True):
        state["route"], state["route_reason"] = "local_only", "web search disabled for this request"
    elif not state.get("include_vector_search", True):
        state["route"], state["route_reason"] = "web_and_local", "local search disabled for this request"
    elif not has_model_credentials():
        state["route"], state["route_reason"] = "web_and_local", "fallback: no model configured"
    else:
        try:
            llm = (provider or get_model_provider("router")).with_structured_output(RouteDecision)
            external_calls.increment("llm", model="router")
            _count_llm(state, "router")
            decision = llm.invoke([SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=f"Question: {state['query']}")])
            state["route"], state["route_reason"] = decision.route, decision.reason
        except Exception as exc:
            _warn(state, "router", exc)
            state["route"], state["route_reason"] = "web_and_local", "fallback: router model failed"
    _timing(state, "router_ms", started)
    return state


# ---------------------------------------------------------------------------
# Research (tool calling)
# ---------------------------------------------------------------------------

RESEARCH_PROMPT = (
    "You gather evidence for a research question. Call the available search tools with short, "
    "specific queries in your own words. You may call several tools or the same tool with "
    "different queries. Do not answer the question yourself; only call tools."
)


def _plan_tool_calls(state: AgentState, allowed: set[str], provider=None) -> tuple[list[dict], str]:
    query = state.get("search_query") or state["query"]
    fallback = [{"name": name, "args": {"query": query}} for name in sorted(allowed)]
    if not has_model_credentials():
        return fallback, "fallback: no model configured"
    tools = [tool for tool in (web_search_tool, local_search_tool) if tool.name in allowed]
    feedback = ""
    if state.get("loop_count", 0):
        previous = sorted({call["args"].get("query", "") for call in state.get("tool_calls", []) if call.get("args")})
        feedback = (
            f"\nPrevious queries did not find enough: {previous}."
            f"\nWhat was missing: {state.get('factcheck_missing') or 'unspecified'}."
            f"\nSuggested new query: {query}"
        )
    try:
        llm = (provider or get_model_provider("research")).bind_tools(tools)
        external_calls.increment("llm", model="research")
        _count_llm(state, "research")
        reply = llm.invoke([SystemMessage(content=RESEARCH_PROMPT), HumanMessage(content=f"Question: {state['query']}{feedback}")])
    except Exception as exc:
        _warn(state, "research", exc)
        return fallback, "fallback: research model failed"
    calls = [{"name": call.get("name"), "args": call.get("args"), "id": call.get("id")} for call in getattr(reply, "tool_calls", None) or []]
    if not calls:
        state.setdefault("warnings", []).append("The research model made no tool call; searching with the question.")
        return fallback, "fallback: model made no tool call"
    return calls[:MAX_TOOL_CALLS_PER_PASS], "model"


def run_tool_research(state: AgentState, provider=None) -> AgentState:
    started = time.perf_counter()
    allowed = _allowed_tools(state)
    state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
    if not allowed:
        state.setdefault("warnings", []).append("No search tool is enabled for this request.")
        _timing(state, "research_ms", started)
        return state

    calls, planned_by = _plan_tool_calls(state, allowed, provider)
    with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
        records = list(pool.map(lambda call: execute_tool_call(call, allowed), calls))

    web, local = [], []
    history = list(state.get("tool_calls") or [])
    for record in records:
        (web if record["name"] == WEB_SEARCH else local).extend(record["results"])
        history.append(
            {
                "loop": state.get("loop_count", 0),
                "planned_by": planned_by,
                "name": record["name"],
                "args": record["args"],
                "result_count": len(record["results"]),
                "latency_ms": record["latency_ms"],
                "error": record["error"],
                "reranker_applied": (record.get("retrieval") or {}).get("reranker_applied"),
            }
        )
        if record["error"]:
            state.setdefault("warnings", []).append(f"{record['name']} failed: {record['error'][:160]}")
    state["tool_calls"] = history
    state["web_results"] = _merge(state.get("web_results") or [], web, lambda item: item.get("url") or item.get("title"), MAX_WEB_RESULTS)
    state["retrieved_chunks"] = _merge(
        state.get("retrieved_chunks") or [], local, lambda item: item.get("id") or item.get("content"), MAX_LOCAL_CHUNKS
    )
    if state["web_results"]:
        scores = [item.get("quality_score", 0.0) for item in state["web_results"]]
        state["source_quality"] = round(sum(scores) / len(scores), 2)
    _timing(state, "research_ms", started)
    return state


# ---------------------------------------------------------------------------
# Fact check (structured verdict)
# ---------------------------------------------------------------------------

FACTCHECK_PROMPT = (
    "You check whether retrieved sources are enough to answer a question. Judge only from the "
    "sources. 'sufficient' means a source states the answer directly. 'contradicted' means "
    "sources give conflicting answers. Otherwise 'insufficient', and say what is missing."
)


def run_structured_factcheck(state: AgentState, provider=None) -> AgentState:
    started = time.perf_counter()
    sources = _source_text(state)
    if not sources.strip():
        verdict = EvidenceVerdict(verdict="insufficient", confidence=0.0, missing="no sources were retrieved")
    elif not has_model_credentials():
        verdict = EvidenceVerdict(verdict="sufficient", confidence=0.55)
    else:
        try:
            llm = (provider or get_model_provider("fact_check")).with_structured_output(EvidenceVerdict)
            external_calls.increment("llm", model="fact_check")
            _count_llm(state, "factcheck")
            verdict = llm.invoke(
                [
                    SystemMessage(content=FACTCHECK_PROMPT),
                    HumanMessage(content=f"Question: {state['query']}\n\nSources:\n{sources[:9000]}"),
                ]
            )
        except Exception as exc:
            _warn(state, "factcheck", exc)
            verdict = EvidenceVerdict(verdict="sufficient", confidence=0.55)
    state["factcheck_verdict"] = verdict.verdict
    state["factcheck_missing"] = verdict.missing
    state["is_grounded"] = verdict.verdict == "sufficient"
    state["confidence_score"] = float(verdict.confidence)
    state["grounding_sources"] = list(verdict.supporting_sources) or _collect_sources(state)
    _timing(state, "factcheck_ms", started)
    return state


def decide_after_factcheck(state: AgentState) -> str:
    verdict = state.get("factcheck_verdict", "insufficient")
    if verdict == "sufficient":
        return "synthesis"
    if state.get("loop_count", 0) < state.get("max_loops", 2):
        return "rewrite"
    return "synthesis" if verdict == "contradicted" else "refuse"


# ---------------------------------------------------------------------------
# Query rewrite and refusal
# ---------------------------------------------------------------------------

REWRITE_PROMPT = (
    "A search did not find enough evidence. Write one new search query that is more likely to "
    "find the missing information. Use different words from the previous queries."
)


def run_rewrite(state: AgentState, provider=None) -> AgentState:
    started = time.perf_counter()
    previous = sorted({call["args"].get("query", "") for call in state.get("tool_calls", []) if call.get("args")})
    new_query = state.get("search_query") or state["query"]
    if has_model_credentials():
        try:
            llm = (provider or get_model_provider("rewrite")).with_structured_output(QueryRewrite)
            external_calls.increment("llm", model="rewrite")
            _count_llm(state, "rewrite")
            rewrite = llm.invoke(
                [
                    SystemMessage(content=REWRITE_PROMPT),
                    HumanMessage(
                        content=(
                            f"Question: {state['query']}\nPrevious queries: {previous}\n"
                            f"Fact check verdict: {state.get('factcheck_verdict')}\n"
                            f"Missing or conflicting: {state.get('factcheck_missing') or 'unspecified'}"
                        )
                    ),
                ]
            )
            new_query = rewrite.query.strip() or new_query
        except Exception as exc:
            _warn(state, "rewrite", exc)
    state["search_query"] = new_query
    state["loop_count"] = state.get("loop_count", 0) + 1
    _timing(state, "rewrite_ms", started)
    return state


def refusal_text(state: AgentState) -> str:
    searches = len(state.get("tool_calls") or [])
    missing = state.get("factcheck_missing") or "the sources did not state an answer"
    return (
        f"{REFUSAL_PREFIX} I ran {searches} searches over {state.get('loop_count', 0) + 1} attempts "
        f"and could not find enough evidence to answer reliably. What was missing: {missing}"
    )


def run_refusal(state: AgentState) -> AgentState:
    state["final_answer"] = refusal_text(state)
    state["answer_refused"] = True
    state["citations"] = []
    state["confidence_score"] = 0.0
    state["key_facts"] = []
    state["follow_up_questions"] = []
    return state


def max_loops_from_env() -> int:
    return max(0, int(os.getenv("AGENT_MAX_LOOPS", "2")))
