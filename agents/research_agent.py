"""
Research Agent: Uses Tavily to search the web and return structured results.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage
from tavily import TavilyClient

from core.model_provider import get_model_provider, has_model_credentials
from core.source_utils import source_quality
from core.state import AgentState
from evaluation.call_counter import external_calls


def _fallback_result(query: str, error: Exception) -> dict:
    return {
        "title": "Web search unavailable",
        "url": "",
        "content": f"Web search could not run for query '{query}': {error}",
        "score": 0.0,
    }


def _normalize_tavily_results(raw_results) -> list[dict]:
    """Normalize Tavily tool variants into a list of result dictionaries."""
    if isinstance(raw_results, dict):
        if isinstance(raw_results.get("results"), list):
            return [item for item in raw_results["results"] if isinstance(item, dict)]
        if raw_results.get("answer"):
            return [
                {
                    "title": "Tavily answer",
                    "url": "",
                    "content": raw_results.get("answer", ""),
                    "score": 0.0,
                }
            ]
        return [raw_results]

    if isinstance(raw_results, list):
        normalized = []
        for item in raw_results:
            if isinstance(item, dict):
                normalized.append(item)
            elif isinstance(item, str) and item.strip():
                normalized.append(
                    {
                        "title": "Tavily result",
                        "url": "",
                        "content": item,
                        "score": 0.0,
                    }
                )
        return normalized

    if isinstance(raw_results, str) and raw_results.strip():
        return [
            {
                "title": "Tavily result",
                "url": "",
                "content": raw_results,
                "score": 0.0,
            }
        ]

    return []


def run_research_agent(state: AgentState) -> AgentState:
    """Search the web for information relevant to the query."""
    tavily_key = os.getenv("TAVILY_API_KEY")
    model_configured = has_model_credentials()

    if not state.get("include_web_search", True):
        state["web_results"] = []
        state.setdefault("warnings", []).append("Web search disabled for this request.")
        return state

    if not tavily_key:
        state["web_results"] = [
            {
                "title": "Web search not configured",
                "url": "",
                "content": "Set TAVILY_API_KEY to enable live web research.",
                "score": 0.0,
            }
        ]
        state.setdefault("warnings", []).append("Tavily is not configured; web search skipped.")
        return state

    search_queries = [state["query"]]
    planning_started = time.perf_counter()
    if model_configured:
        llm = get_model_provider("research")

        query_gen_prompt = f"""Generate 2 optimal web search queries for this question.
Return ONLY a JSON array of strings. No explanation.
Research type: {state.get('query_type', 'factual')}
Subquestions: {state.get('subquestions', [])}
Question: {state['query']}"""

        try:
            external_calls.increment("llm", model=llm.model)
            response = llm.invoke([HumanMessage(content=query_gen_prompt)])
            parsed = json.loads(response.content)
            if isinstance(parsed, list) and parsed:
                search_queries = [str(item) for item in parsed[:2]]
        except Exception:
            search_queries = [state["query"]]
    state.setdefault("timings", {})["query_planning_ms"] = round(
        (time.perf_counter() - planning_started) * 1000, 2
    )

    client = TavilyClient(api_key=tavily_key)
    search_options = {
        "max_results": int(os.getenv("MAX_SEARCH_RESULTS", 5)),
        "search_depth": "advanced",
        "include_answer": True,
        "include_raw_content": True,
        "include_images": False,
    }

    def search(query):
        try:
            external_calls.increment("tavily")
            return _normalize_tavily_results(client.search(query, **search_options))
        except Exception as exc:
            return [_fallback_result(query, exc)]

    web_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, len(search_queries))) as executor:
        batches = list(executor.map(search, search_queries[:2]))
    all_results = [item for batch in batches for item in batch]
    state.setdefault("timings", {})["web_search_ms"] = round(
        (time.perf_counter() - web_started) * 1000, 2
    )

    seen_urls = set()
    unique_results = []
    for result in all_results:
        if not isinstance(result, dict):
            continue
        url = result.get("url", "")
        if url and url in seen_urls:
            continue
        seen_urls.add(url)
        quality, authority = source_quality(url, result.get("score"))
        result["quality_score"] = quality
        result["authority"] = authority
        result["source_type"] = "web"
        unique_results.append(result)

    state["web_results"] = unique_results[:5]
    if unique_results:
        state["source_quality"] = round(
            sum(item.get("quality_score", 0.0) for item in unique_results[:5]) / len(unique_results[:5]),
            2,
        )
    return state
