"""Record which Groq models are callable right now, with rate limits and a probe latency.

Writes evaluation/results/provider_snapshots/groq_<UTC timestamp>.json. The API key is read
from GROQ_API_KEY (or injected by a proxy) and is never written anywhere.

    python scripts/snapshot_groq_models.py --probe openai/gpt-oss-120b qwen/qwen3.8-27b
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE_URL = "https://api.groq.com/openai/v1"
RATE_LIMIT_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens")
PROBE_PROMPT = "Is Paris the capital of France? Answer with exactly one word: YES or NO."


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def _probe(client: httpx.Client, model: str) -> dict:
    started = time.perf_counter()
    response = client.post(
        f"{BASE_URL}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": PROBE_PROMPT}],
            "max_tokens": 200,
            "temperature": 0,
        },
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    result = {
        "model": model,
        "http_status": response.status_code,
        "latency_ms": round(elapsed_ms, 2),
        "rate_limits": {name: response.headers.get(name) for name in RATE_LIMIT_HEADERS},
    }
    if response.status_code == 200:
        body = response.json()
        message = body["choices"][0]["message"]
        result["answer"] = message.get("content")
        result["has_reasoning_field"] = bool(message.get("reasoning"))
        result["usage"] = {
            key: body.get("usage", {}).get(key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
    else:
        result["error"] = response.text[:300]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", nargs="*", default=[], help="model IDs to call once")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results/provider_snapshots"))
    args = parser.parse_args()

    headers = {"Authorization": f"Bearer {os.getenv('GROQ_API_KEY') or 'proxy-injected'}"}
    with httpx.Client(headers=headers, timeout=60) as client:
        listing = client.get(f"{BASE_URL}/models")
        listing.raise_for_status()
        models = sorted(item["id"] for item in listing.json().get("data", []))
        probes = [_probe(client, model) for model in args.probe]

    now = datetime.now(timezone.utc)
    snapshot = {
        "provider": "groq",
        "captured_at": now.isoformat(),
        "git_sha": _git_sha(),
        "model_count": len(models),
        "models": models,
        "llama_3_3_70b_versatile_listed": "llama-3.3-70b-versatile" in models,
        "probes": probes,
        "note": "Rate-limit headers are per account tier: requests per day and tokens per minute.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / f"groq_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps(snapshot, indent=2))
    print(f"wrote {target}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
