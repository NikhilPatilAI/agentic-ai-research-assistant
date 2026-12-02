"""Tools the research agent can call through LLM tool calling (``bind_tools``).

The model sees each tool's name, description and argument schema, writes its own query, and
asks for one or more calls. ``execute_tool_call`` validates the request, runs it, and returns
structured results for the graph state plus a short text summary for the model. Summaries are
kept short on purpose: free-tier token limits are tight.

Web search settings (environment):
    TAVILY_SEARCH_DEPTH       basic (default) or advanced
    TAVILY_TIMEOUT_SECONDS    default 10
    MAX_SEARCH_RESULTS        default 5
"""

from __future__ import annotations

import os
import time

from langchain_core.tools import tool

from core.source_utils import source_quality
from evaluation.call_counter import external_calls

WEB_SEARCH = "web_search"
LOCAL_SEARCH = "search_local_corpus"


@tool(WEB_SEARCH)
def web_search_tool(query: str) -> str:
    """Search the live web. Use for recent events, anything after 2022, prices, schedules,
    news, or when the local encyclopedia is unlikely to cover the topic."""
    return _summarise(web_search(query))


@tool(LOCAL_SEARCH)
def local_search_tool(query: str) -> str:
    """Search the local knowledge base: about 15,000 English Wikipedia articles (2022 snapshot)
    plus any uploaded documents. Use for stable, encyclopedic facts."""
    from retrieval.search import search_local_corpus

    return _summarise(search_local_corpus(query, k=5)[0])


def tools_for_route(route: str) -> list:
    return [local_search_tool] if route == "local_only" else [web_search_tool, local_search_tool]


def web_search(query: str, max_results: int | None = None) -> list[dict]:
    from tavily import TavilyClient

    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    external_calls.increment("tavily")
    response = TavilyClient(api_key=key).search(
        query,
        search_depth=os.getenv("TAVILY_SEARCH_DEPTH", "basic"),
        max_results=int(max_results or os.getenv("MAX_SEARCH_RESULTS", 5)),
        include_answer=False,
        include_raw_content=False,
        timeout=float(os.getenv("TAVILY_TIMEOUT_SECONDS", "10")),
    )
    results = []
    for item in response.get("results", []):
        url = item.get("url", "")
        quality, authority = source_quality(url, item.get("score"))
        results.append(
            {
                "title": item.get("title", ""),
                "url": url,
                "content": item.get("content", ""),
                "score": item.get("score", 0.0),
                "quality_score": quality,
                "authority": authority,
                "source_type": "web",
            }
        )
    return results


def _summarise(results: list[dict], limit: int = 5, chars: int = 220) -> str:
    if not results:
        return "No results."
    lines = []
    for index, item in enumerate(results[:limit], start=1):
        title = item.get("title") or item.get("metadata", {}).get("title") or item.get("metadata", {}).get("source", "")
        text = " ".join(str(item.get("content", "")).split())[:chars]
        lines.append(f"{index}. {title}: {text}")
    return "\n".join(lines)


def execute_tool_call(call: dict, allowed: set[str]) -> dict:
    """Run one tool call from the model. Never raises; errors are returned in the record.

    Returns {name, args, results, summary, latency_ms, error}.
    """
    name = call.get("name", "")
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    record = {"name": name, "args": args, "results": [], "summary": "", "latency_ms": 0.0, "error": None}
    if name not in allowed:
        record["error"] = f"tool {name!r} is not available for this route"
        record["summary"] = f"Error: {record['error']}."
        return record
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        record["error"] = "missing or empty 'query' argument"
        record["summary"] = f"Error: {record['error']}."
        return record
    started = time.perf_counter()
    try:
        if name == WEB_SEARCH:
            record["results"] = web_search(query.strip())
        else:
            from retrieval.search import search_local_corpus

            record["results"], info = search_local_corpus(query.strip(), k=5)
            record["retrieval"] = info
        record["summary"] = _summarise(record["results"])
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["summary"] = f"Error: the {name} tool failed."
    record["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return record
