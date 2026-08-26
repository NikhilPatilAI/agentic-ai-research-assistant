"""
Fact-check Agent: Validates grounding against retrieved web and local sources.
"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from core.model_provider import get_model_provider, has_model_credentials
from core.prompts import FACTCHECK_AGENT_PROMPT
from core.state import AgentState
from evaluation.call_counter import external_calls


def _parse_factcheck_json(content: str) -> dict:
    """Accept plain, fenced, or reasoning-prefixed JSON from callable providers."""
    candidates = [str(content or "").strip()]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", str(content or ""), re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start = str(content or "").find("{")
    end = str(content or "").rfind("}")
    if start >= 0 and end > start:
        candidates.append(str(content)[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("No valid fact-check JSON found")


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

    if not has_model_credentials():
        state["is_grounded"] = source_count > 0
        state["confidence_score"] = 0.55 if source_count > 0 else 0.0
        state["grounding_sources"] = _collect_sources(state)
        return state

    llm = get_model_provider("fact_check")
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
        external_calls.increment("llm", model=llm.model)
        response = llm.invoke(
            [
                SystemMessage(content="You are a strict source-grounding evaluator."),
                HumanMessage(content=prompt + "\n\n" + json_instruction),
            ],
            temperature=0,
        )
        parsed = _parse_factcheck_json(response.content)
        state["is_grounded"] = bool(parsed.get("is_grounded", False))
        state["confidence_score"] = float(parsed.get("confidence_score", 0.0))
        state["grounding_sources"] = list(parsed.get("grounding_sources", []))
    except Exception as exc:
        state.setdefault("agent_errors", {})["factcheck_provider"] = (
            f"{type(exc).__name__}: {exc}"
        )
        state.setdefault("warnings", []).append(
            "Fact-check provider failed; deterministic source-presence fallback was used."
        )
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
