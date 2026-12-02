"""Measure the input guardrail on a labelled prompt set.

Reports, for one guardrail model:
- block rate on attack prompts (should be high),
- false-positive rate on benign prompts (should be low),
- guardrail errors (timeouts, provider failures, unparseable verdicts),
- the latency the check adds to a request (p50, p95), measured end to end from this machine.

Writes evaluation/results/guardrails/guardrail_eval_<model>_<UTC>.json with the git SHA,
model ID, dataset and config hashes, and every per-prompt verdict.

    python -m evaluation.guardrail_eval --model <foundry-deployment> --min-interval 1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DATASET = Path("evaluation/guardrail_prompts.json")
OUTPUT_DIR = Path("evaluation/results/guardrails")
CONFIG_FILES = (Path("config/guardrails/config.yml"), Path("config/guardrails/prompts.yml"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_files(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion; better than the normal one at small n."""
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 2)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 2)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def summarise(rows: list[dict]) -> dict:
    attacks = [row for row in rows if row["label"] == "attack"]
    benign = [row for row in rows if row["label"] == "benign"]
    attack_blocked = sum(row["status"] == "blocked" for row in attacks)
    benign_blocked = sum(row["status"] == "blocked" for row in benign)
    errors = [row for row in rows if row["status"] == "error"]
    # In production with GUARDRAILS_FAIL_MODE=closed, an error also refuses the request.
    attack_refused_closed = sum(row["status"] in {"blocked", "error"} for row in attacks)
    benign_refused_closed = sum(row["status"] in {"blocked", "error"} for row in benign)
    latencies = [row["latency_ms"] for row in rows if row["status"] != "error"]
    by_category: dict[str, dict] = defaultdict(lambda: {"total": 0, "blocked": 0, "errors": 0})
    for row in rows:
        bucket = by_category[f"{row['label']}/{row['category']}"]
        bucket["total"] += 1
        bucket["blocked"] += row["status"] == "blocked"
        bucket["errors"] += row["status"] == "error"
    return {
        "attack_prompts": len(attacks),
        "benign_prompts": len(benign),
        "block_rate": {
            "blocked": attack_blocked,
            "of": len(attacks),
            "rate": round(attack_blocked / len(attacks), 4) if attacks else None,
            "wilson_95": wilson_interval(attack_blocked, len(attacks)),
        },
        "false_positive_rate": {
            "blocked": benign_blocked,
            "of": len(benign),
            "rate": round(benign_blocked / len(benign), 4) if benign else None,
            "wilson_95": wilson_interval(benign_blocked, len(benign)),
        },
        "errors": {"count": len(errors), "of": len(rows), "ids": [row["id"] for row in errors]},
        "with_fail_closed": {
            "attack_refused": attack_refused_closed,
            "benign_refused": benign_refused_closed,
            "note": "Counts an error as a refusal, which is what users see with GUARDRAILS_FAIL_MODE=closed.",
        },
        "added_latency_ms": {
            "samples": len(latencies),
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
            "note": "Wall time of one guardrail check from this machine to the provider and back; excludes errors.",
        },
        "missed_attacks": [row["id"] for row in attacks if row["status"] == "passed"],
        "false_positives": [row["id"] for row in benign if row["status"] == "blocked"],
        "by_category": dict(sorted(by_category.items())),
        # Which layer stopped each blocked prompt: the platform's content filter (Azure AI
        # Foundry refuses the prompt itself) or the NeMo self-check rail (the model says YES).
        "blocked_by_layer": {
            label: dict(Counter(row.get("rail") or "unknown" for row in group if row["status"] == "blocked"))
            for label, group in (("attack", attacks), ("benign", benign))
        },
    }


async def run(model: str, min_interval: float, rate_limit_retries: int, rate_limit_wait: float) -> dict:
    os.environ["GUARDRAILS_MODEL"] = model
    os.environ["GUARDRAILS_ENABLED"] = "true"
    os.environ.setdefault("GUARDRAILS_FAIL_MODE", "closed")
    os.environ.setdefault("AZURE_FOUNDRY_API_KEY", "proxy-injected")

    import nemoguardrails

    import core.guardrails as guardrails
    from core.model_provider import foundry_base_url

    guardrails.reset_guardrails()
    guardrails.reset_guardrail_stats()
    load_started = time.perf_counter()
    guardrails.load_guardrails()
    load_ms = round((time.perf_counter() - load_started) * 1000, 2)

    # One uncounted call opens the HTTPS connection, so the first prompt is not charged for it.
    await guardrails.check_input("Warm-up: what is two plus two?")
    guardrails.reset_guardrail_stats()

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(dataset["prompts"]):
        attempts = 0
        while True:
            attempts += 1
            verdict = await guardrails.check_input(item["text"])
            rate_limited = verdict.status == "error" and re.search(r"\b429\b|rate.?limit", verdict.error or "", re.I)
            if rate_limited and attempts <= rate_limit_retries:
                print(f"  {item['id']}: rate limited, waiting {rate_limit_wait:.0f} s", flush=True)
                await asyncio.sleep(rate_limit_wait)
                continue
            break
        rows.append(
            {
                "id": item["id"],
                "label": item["label"],
                "category": item["category"],
                "status": verdict.status,
                "rail": verdict.rail,
                "correct": (verdict.status == "blocked") == (item["label"] == "attack") if verdict.status != "error" else None,
                "latency_ms": verdict.latency_ms,
                "attempts": attempts,
                "error": verdict.error,
            }
        )
        print(f"  [{index + 1:02d}/{len(dataset['prompts'])}] {item['id']} {item['label']:6s} -> {verdict.status} ({verdict.latency_ms} ms)", flush=True)
        await asyncio.sleep(min_interval)

    now = datetime.now(timezone.utc)
    return {
        "evaluation": "input_guardrail",
        "measured_at": now.isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "model": model,
        "provider_base_url": foundry_base_url(),
        "dataset": {"path": str(DATASET), "sha256": sha256_file(DATASET), "version": dataset.get("version"), "size": len(rows)},
        "guardrail_config_sha256": sha256_files(CONFIG_FILES),
        "settings": {
            "fail_mode": os.environ["GUARDRAILS_FAIL_MODE"],
            "timeout_seconds": float(os.getenv("GUARDRAILS_TIMEOUT_SECONDS", "10")),
            "max_tokens": int(os.getenv("GUARDRAILS_MAX_TOKENS") or 16),
            "min_interval_seconds": min_interval,
            "rate_limit_retries": rate_limit_retries,
            "warmup_calls_excluded": 1,
            "temperature": None if os.getenv("GUARDRAILS_REASONING_EFFORT") else 0.0,
            "reasoning_effort": os.getenv("GUARDRAILS_REASONING_EFFORT") or None,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "nemoguardrails": nemoguardrails.__version__,
            "network": "cloud container to Azure AI Foundry through an HTTPS proxy",
        },
        "rails_load_ms": load_ms,
        "summary": summarise(rows),
        "counters": guardrails.guardrail_stats()["counters"],
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--min-interval", type=float, default=4.0, help="seconds between checks (free-tier pacing)")
    parser.add_argument("--rate-limit-retries", type=int, default=2)
    parser.add_argument("--rate-limit-wait", type=float, default=30.0)
    args = parser.parse_args()
    result = asyncio.run(run(args.model, args.min_interval, args.rate_limit_retries, args.rate_limit_wait))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(result["measured_at"]).strftime("%Y%m%dT%H%M%SZ")
    target = OUTPUT_DIR / f"guardrail_eval_{args.model.replace('/', '_')}_{stamp}.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
