"""Record what the Azure AI Foundry deployments can do, as evidence for the model choices.

For each deployment: the model name the response reports, whether a non-default temperature is
accepted, whether function tools work on chat completions with each reasoning effort, and the
round-trip time of a short request (median of 3). Also the per-minute rate limits from the
response headers. The endpoint is written with the resource name hidden.

    python scripts/snapshot_foundry.py gpt-6-sol gpt-6-astra gpt-5.6-sol DeepSeek-V4.1-Flash-1017
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.model_provider import foundry_api_key, foundry_base_url, public_base_url  # noqa: E402

TOOL = {"type": "function", "function": {"name": "search_local_corpus", "description": "Search a Wikipedia corpus.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
QUESTION = [{"role": "system", "content": "Use the search tool to find evidence before answering."},
            {"role": "user", "content": "Who directed the 1953 western The Tall Texan?"}]


def probe(client: httpx.Client, base: str, deployment: str) -> dict:
    def post(body: dict) -> httpx.Response:
        return client.post(f"{base}chat/completions", json={"model": deployment, **body})

    short = {"messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_completion_tokens": 300}
    timings, served, limits = [], None, {}
    for _ in range(3):
        started = time.perf_counter()
        response = post(short)
        timings.append(round((time.perf_counter() - started) * 1000, 1))
        if response.status_code == 200:
            served = response.json().get("model")
            limits = {k: v for k, v in response.headers.items() if k in ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens")}
    temperature = post({**short, "temperature": 0.1})
    tools = {}
    for effort in (None, "none", "low"):
        body = {"messages": QUESTION, "tools": [TOOL], "max_completion_tokens": 800}
        if effort:
            body["reasoning_effort"] = effort
        started = time.perf_counter()
        response = post(body)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        if response.status_code == 200:
            message = response.json()["choices"][0]["message"]
            tools[str(effort)] = {"ok": True, "ms": elapsed, "tool_calls": [c["function"]["name"] for c in message.get("tool_calls") or []]}
        else:
            tools[str(effort)] = {"ok": False, "status": response.status_code,
                                  "error": response.json().get("error", {}).get("message", "")[:200]}
    return {
        "deployment": deployment,
        "served_model": served,
        "short_request_ms": {"samples": timings, "median": statistics.median(timings)},
        "non_default_temperature_accepted": temperature.status_code == 200,
        "temperature_error": None if temperature.status_code == 200 else temperature.json().get("error", {}).get("message", "")[:200],
        "function_tools_on_chat_completions_by_reasoning_effort": tools,
        "rate_limits_per_minute": limits,
    }


def main() -> int:
    deployments = sys.argv[1:]
    base = foundry_base_url()
    if not deployments or not base:
        raise SystemExit("usage: AZURE_FOUNDRY_ENDPOINT=... python scripts/snapshot_foundry.py <deployment> ...")
    headers = {"Authorization": f"Bearer {foundry_api_key() or 'proxy-injected'}"}
    with httpx.Client(headers=headers, timeout=90) as client:
        rows = [probe(client, base, name) for name in deployments]
    now = datetime.now(timezone.utc)
    snapshot = {
        "provider": "azure_foundry",
        "captured_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "endpoint": public_base_url(base),
        "api": "OpenAI-compatible v1 chat completions",
        "deployments": rows,
        "note": "Round-trip times are from a cloud container through an HTTPS proxy, 3 samples each; a smoke probe, not a benchmark.",
    }
    target = Path("evaluation/results/provider_snapshots") / f"foundry_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    for row in rows:
        print(row["deployment"], row["served_model"], row["short_request_ms"]["median"], "ms",
              {k: v["ok"] for k, v in row["function_tools_on_chat_completions_by_reasoning_effort"].items()})
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
