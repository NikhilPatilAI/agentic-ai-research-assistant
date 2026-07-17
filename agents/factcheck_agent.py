"""
Fact-check Agent: Validates grounding against retrieved web and local sources.
"""

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from core.prompts import FACTCHECK_AGENT_PROMPT
from core.state import AgentState


def _source_text(state: AgentState) -> str:
    web = [
        f"[Web {idx + 1}] {item.get('title', '')}: {item.get('content', '')} {item.get('url', '')}"
        for idx, item in enumerate(state.get("web_results", []))
    ]
    docs = [
        f"[Doc {idx + 1}] {item.get('content', '')} Source: {item.get('metadata', {}).get('source', '')}"
        for idx, item in enumerate(state.get("retrieved_chunks", []))
    ]
    return "\n\n".join(web + docs)


def run_factcheck_agent(state: AgentState) -> AgentState:
    """
    Check whether enough source material exists to synthesize a grounded answer.

    The final answer is produced after this step, so this agent validates source
    sufficiency and records source identifiers for the synthesis step.
    """
    sources = _source_text(state)
    source_count = len(state.get("web_results", [])) + len(state.get("retrieved_chunks", []))

    if not sources.strip():
        state["is_grounded"] = False
        state["confidence_score"] = 0.0
        state["grounding_sources"] = []
        return state

    if not os.getenv("GROQ_API_KEY"):
        state["is_grounded"] = source_count > 0
        state["confidence_score"] = 0.55 if source_count > 0 else 0.0
        state["grounding_sources"] = _collect_sources(state)
        return state

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    prompt = FACTCHECK_AGENT_PROMPT.format(
        sources=sources[:12000],
        answer=f"Proposed answer should address: {state['query']}",
    )
    json_instruction = """
Return ONLY JSON with keys:
{
  "is_grounded": boolean,
  "confidence_score": number between 0 and 1,
  "grounding_sources": array of source names or urls
}
"""

    try:
        response = llm.invoke(
            [
                SystemMessage(content="You are a strict source-grounding evaluator."),
                HumanMessage(content=prompt + "\n\n" + json_instruction),
            ]
        )
        parsed = json.loads(response.content)
        state["is_grounded"] = bool(parsed.get("is_grounded", False))
        state["confidence_score"] = float(parsed.get("confidence_score", 0.0))
        state["grounding_sources"] = list(parsed.get("grounding_sources", []))
    except Exception:
        state["is_grounded"] = source_count > 0
        state["confidence_score"] = 0.55 if source_count > 0 else 0.0
        state["grounding_sources"] = _collect_sources(state)

    return state


def _collect_sources(state: AgentState) -> list[str]:
    sources = []
    for item in state.get("web_results", []):
        source = item.get("url") or item.get("title")
        if source:
            sources.append(source)
    for item in state.get("retrieved_chunks", []):
        source = item.get("metadata", {}).get("source")
        if source:
            sources.append(source)
    return sources
