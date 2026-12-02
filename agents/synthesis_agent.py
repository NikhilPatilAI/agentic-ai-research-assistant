"""
Synthesis Agent: Produces structured, cited research answers.
"""

import json
import re
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from core.model_provider import get_model_provider, has_model_credentials
from core.prompts import SYNTHESIS_AGENT_PROMPT
from core.state import AgentState
from evaluation.call_counter import external_calls


class SynthesisOutput(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    key_facts: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


def _sources_as_text(state: AgentState) -> str:
    items = []
    for idx, result in enumerate(state.get("web_results", []), start=1):
        items.append(
            f"[Source {idx}] {result.get('title', 'Web result')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Content: {result.get('content', '')}"
        )
    offset = len(items)
    for idx, chunk in enumerate(state.get("retrieved_chunks", []), start=1):
        source = chunk.get("metadata", {}).get("source", "document")
        items.append(
            f"[Source {offset + idx}] {source}\n"
            f"Content: {chunk.get('content', '')}"
        )
    return "\n\n".join(items)


def _fallback_answer(state: AgentState) -> SynthesisOutput:
    sources = _sources_as_text(state)
    if not sources:
        answer = (
            "I could not find configured web or local knowledge-base sources for this query. "
            "Add API keys and ingest documents, then retry the request."
        )
    else:
        answer = (
            "I found source material, but the synthesis LLM is not configured or did not return "
            "valid structured output. Review the cited sources below and set the Azure AI Foundry "
            "endpoint, key and deployment (AZURE_FOUNDRY_*, PRIMARY_MODEL) for full answers."
        )
    return SynthesisOutput(
        answer=answer,
        citations=state.get("grounding_sources", []),
        confidence_score=float(state.get("confidence_score", 0.0)),
        key_facts=[],
        follow_up_questions=[],
    )


def _parse_synthesis_output(content: str) -> SynthesisOutput:
    """Parse JSON output even if the model wraps it in markdown."""
    candidates = [content.strip()]

    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())

    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(content[start : end + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return SynthesisOutput.model_validate_json(candidate)
        except ValidationError:
            try:
                return SynthesisOutput(**json.loads(candidate))
            except Exception:
                continue
        except ValueError:
            try:
                return SynthesisOutput(**json.loads(candidate))
            except Exception:
                continue

    raise ValueError("No valid synthesis JSON found")


def run_synthesis_agent(state: AgentState) -> AgentState:
    """Generate the final structured research answer."""
    if not has_model_credentials():
        output = _fallback_answer(state)
    else:
        llm = get_model_provider("synthesis")
        prompt = SYNTHESIS_AGENT_PROMPT.format(
            query=state["query"],
            web_results=json.dumps(state.get("web_results", []), ensure_ascii=False)[:10000],
            retrieved_chunks=json.dumps(state.get("retrieved_chunks", []), ensure_ascii=False)[:10000],
            is_grounded=state.get("is_grounded", False),
            answer_style=state.get("answer_style", "concise"),
        )
        schema_instruction = """
Return ONLY valid JSON matching:
{
  "answer": "1-3 concise paragraphs with [Source N] citations",
  "citations": ["url or document source"],
  "confidence_score": 0.0,
  "key_facts": ["fact"],
  "follow_up_questions": ["question"]
}
Style rules:
- concise: 1 short paragraph.
- detailed: 3-5 paragraphs with nuance.
- bullets: answer primarily as bullet points.
- report: executive summary plus key sections.
"""
        try:
            external_calls.increment("llm", model=llm.model)
            response = llm.invoke(
                [
                    SystemMessage(content="You synthesize source-grounded research answers."),
                    HumanMessage(content=prompt + "\n\n" + schema_instruction),
                ],
                temperature=0.1,
            )
            try:
                output = _parse_synthesis_output(response.content)
            except Exception as parse_exc:
                content = response.content.strip()
                if not content:
                    raise parse_exc
                print(
                    f"Synthesis JSON parse failed; using text answer: {type(parse_exc).__name__}: {parse_exc}",
                    file=sys.stderr,
                )
                output = SynthesisOutput(
                    answer=content,
                    citations=state.get("grounding_sources", []),
                    confidence_score=max(float(state.get("confidence_score", 0.0)), 0.55),
                    key_facts=[],
                    follow_up_questions=[],
                )
        except Exception as exc:
            print(f"Synthesis agent failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            state.setdefault("agent_errors", {})["synthesis_provider"] = f"{type(exc).__name__}: {exc}"
            state.setdefault("warnings", []).append("Synthesis provider failed; a fallback answer was returned.")
            output = _fallback_answer(state)

    state["final_answer"] = output.answer
    state["citations"] = output.citations
    state["confidence_score"] = output.confidence_score
    state["key_facts"] = output.key_facts
    state["follow_up_questions"] = output.follow_up_questions
    return state
