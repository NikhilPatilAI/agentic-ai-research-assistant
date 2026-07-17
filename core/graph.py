"""
LangGraph state machine that orchestrates all 4 agents.
Flow: Research Agent -> Retrieval Agent -> Fact-Check Agent -> Synthesis Agent
With conditional routing based on fact-check results.
"""

import time

from langgraph.graph import END, StateGraph

from agents.factcheck_agent import run_factcheck_agent
from agents.research_agent import run_research_agent
from agents.retrieval_agent import run_retrieval_agent
from agents.synthesis_agent import run_synthesis_agent
from core.state import AgentState
from core.source_utils import classify_query, plan_subquestions


def timed_node(name: str, fn):
    """Wrap an agent node with timing and soft-failure metadata."""
    def _node(state: AgentState) -> AgentState:
        start = time.perf_counter()
        status = "complete"
        try:
            result = fn(state)
        except Exception as exc:
            result = state
            status = "error"
            result.setdefault("warnings", []).append(f"{name} agent failed: {type(exc).__name__}: {exc}")
            result.setdefault("agent_errors", {})[name] = f"{type(exc).__name__}: {exc}"
            if name == "synthesis" and not result.get("final_answer"):
                result["final_answer"] = "The research pipeline could not synthesize an answer from the available sources."
                result["confidence_score"] = 0.0

        timings = dict(result.get("agent_timings", {}))
        timings[name] = round((time.perf_counter() - start) * 1000, 2)
        statuses = dict(result.get("agent_statuses", {}))
        statuses[name] = status
        result["agent_timings"] = timings
        result["agent_statuses"] = statuses
        return result

    return _node


def should_retry_or_end(state: AgentState) -> str:
    """
    Conditional edge: if fact-check fails once, route back to retrieval.
    If confidence is too low after retry, end with a caveat.
    Otherwise proceed to synthesis.
    """
    if not state.get("is_grounded", False) and state.get("retrieval_attempts", 0) < 2:
        return "retrieval"
    if state.get("confidence_score", 1.0) < 0.2:
        return "synthesis"
    return "synthesis"


def build_graph():
    """Build and compile the full agent workflow graph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("research", timed_node("research", run_research_agent))
    workflow.add_node("retrieval", timed_node("retrieval", run_retrieval_agent))
    workflow.add_node("factcheck", timed_node("factcheck", run_factcheck_agent))
    workflow.add_node("synthesis", timed_node("synthesis", run_synthesis_agent))

    workflow.set_entry_point("research")
    workflow.add_edge("research", "retrieval")
    workflow.add_edge("retrieval", "factcheck")

    workflow.add_conditional_edges(
        "factcheck",
        should_retry_or_end,
        {
            "retrieval": "retrieval",
            "synthesis": "synthesis",
            END: END,
        },
    )

    workflow.add_edge("synthesis", END)

    return workflow.compile()


graph = build_graph()


async def run_pipeline(
    query: str,
    answer_style: str = "concise",
    include_web_search: bool = True,
    include_vector_search: bool = True,
) -> AgentState:
    """Run the full agentic pipeline for a given query."""
    start = time.time()

    initial_state: AgentState = {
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
        "subquestions": plan_subquestions(query, classify_query(query)),
        "evidence": [],
        "warnings": [],
        "agent_timings": {},
        "agent_statuses": {},
        "agent_errors": {},
        "messages": [],
        "query_type": classify_query(query),
        "answer_style": answer_style,
        "source_quality": 0.0,
        "cache_hit": False,
        "total_tokens_used": 0,
        "latency_ms": 0.0,
        "retrieval_attempts": 0,
        "include_web_search": include_web_search,
        "include_vector_search": include_vector_search,
    }

    result = await graph.ainvoke(initial_state)
    result["latency_ms"] = (time.time() - start) * 1000
    return result
