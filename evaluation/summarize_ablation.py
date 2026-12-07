"""Combine the scored reports of configurations A, B and C into one ablation table.

Reads, per configuration, the answers file (operations: latency, LLM calls, tokens, loops) and
every scoring report for it (quality metrics, possibly from several passes with different metric
sets). Writes evaluation/results/ragas_v2/ablation_summary_<UTC>.json and a Markdown table.

    python -m evaluation.summarize_ablation --results-dir evaluation/results/ragas_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from evaluation.score_answers import ANSWER_METRICS, _percentile

CONFIG_NAMES = {
    "A": "linear pipeline, dense retrieval (August design)",
    "B": "agentic graph (router, tool calling, bounded loop), dense retrieval",
    "C": "agentic graph, hybrid BM25 + dense (RRF), MiniLM cross-encoder over 20",
}


def load_rows(answers: Path) -> list[dict]:
    rows = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest: dict[str, dict] = {}
    for row in rows:  # resumed runs append; keep the last valid row per case
        if not row.get("provider_failure") or row["case_id"] not in latest:
            latest[row["case_id"]] = row
    return list(latest.values())


def operations(rows: list[dict]) -> dict:
    valid = [row for row in rows if not row.get("provider_failure")]
    count = max(1, len(valid))
    return {
        "cases": len(rows),
        "valid_cases": len(valid),
        "provider_failures": len(rows) - len(valid),
        "latency_ms_p50": _percentile([row["latency_ms"] for row in valid], 0.5),
        "latency_ms_p95": _percentile([row["latency_ms"] for row in valid], 0.95),
        "llm_calls_mean": round(sum(row["llm_calls"] for row in valid) / count, 2),
        "tokens_mean": {key: round(sum(row["tokens"][key] for row in valid) / count, 1) for key in ("input", "output")},
        "tavily_calls_total": sum(row.get("tavily_calls", 0) for row in valid),
        "loops": dict(sorted(Counter(row.get("loop_count", 0) for row in valid).items())),
        "refused_by_text_pattern": sum(1 for row in valid if row["refused"]),
        "content_filtered": sum(1 for row in valid if row.get("content_filtered")),
    }


def quality(reports: list[dict]) -> dict:
    """Merge metric summaries from several scoring passes (each metric comes from one pass)."""
    merged: dict = {}
    for report in reports:
        for group, entry in report["summary"].items():
            target = merged.setdefault(group, {})
            for key, value in entry.items():
                if key in ANSWER_METRICS and key not in report["metrics"]:
                    continue
                target.setdefault(key, value)
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("evaluation/results/ragas_v2"))
    parser.add_argument("--judge", default="DeepSeek-V4.1-Flash-1017", help="judge model as written in the report file names")
    args = parser.parse_args()

    configs = {}
    for name in sorted(CONFIG_NAMES):
        folder = args.results_dir / f"config_{name}"
        metas = sorted(folder.glob("answers_*.meta.json"), key=lambda path: path.stat().st_mtime)
        if not metas:
            continue
        meta = json.loads(metas[-1].read_text(encoding="utf-8"))
        answers = folder / f"answers_{meta['fingerprint']}.jsonl"
        reports = [json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted(folder.glob(f"answers_{meta['fingerprint']}_report_{args.judge}_*.json"))]
        configs[name] = {
            "description": CONFIG_NAMES[name],
            "answers_file": str(answers),
            "answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
            "report_files": sorted(str(path) for path in folder.glob(f"answers_{meta['fingerprint']}_report_{args.judge}_*.json")),
            "generation": {key: meta.get(key) for key in ("git_sha", "git_dirty", "settings", "models", "web_search", "dataset_sha256",
                                                           "bm25_index", "reranker_model", "rerank_candidates", "agent_max_loops")},
            "judge": reports[0]["judge"] if reports else None,
            "metrics_scored": sorted({metric for report in reports for metric in report["metrics"]}),
            "judge_max_contexts": sorted({report["max_contexts"] for report in reports}),
            "contexts_per_case": dict(sorted(Counter(len(row["contexts"]) for row in load_rows(answers)).items())),
            "refusal_pattern_disagreements": sorted({case for report in reports for case in report.get("refusal_pattern_disagreements", [])}),
            "judge_usage_total": {key: sum((report.get("judge_usage_total") or {}).get(key, 0) for report in reports) for key in ("calls", "input", "output")},
            "cases_with_score_errors": sorted({case for report in reports for case in report["cases_with_score_errors"]}),
            "operations": operations(load_rows(answers)),
            "quality": quality(reports),
        }

    now = datetime.now(timezone.utc)
    summary = {
        "step": "ablation_summary",
        "created_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dataset": "evaluation/e2e_rag_dataset_v2.json",
        "cost_note": "Tokens per query are recorded; money cost is not computed (provider price page unreachable from the run environment). All runs used free tiers.",
        "configs": configs,
    }
    target = args.results_dir / f"ablation_summary_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(markdown_table(configs))
    print(f"wrote {target}")
    return 0


def _metric(entry: dict | None) -> str:
    if not entry:
        return "not scored"
    interval = entry.get("bootstrap_95")
    return f"{entry['mean']} [{interval[0]}, {interval[1]}] (n={entry['n']})" if interval else f"{entry['mean']} (n={entry['n']})"


def markdown_table(configs: dict) -> str:
    lines = ["| Metric | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]

    def row(label, values):
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    answerable = {name: config["quality"].get("all_answerable", {}) for name, config in configs.items()}
    for metric in ANSWER_METRICS:
        row(metric.replace("_", " "), [_metric(answerable[name].get(metric)) for name in configs])
    row("false refusals (answerable)", [
        f"{answerable[name]['false_refusals']['count']} of {answerable[name]['false_refusals']['of']}" if "false_refusals" in answerable[name] else "n/a"
        for name in configs])
    refusal = {name: config["quality"].get("unanswerable", {}).get("refusal_accuracy") for name, config in configs.items()}
    row("refusal accuracy (unanswerable)", [f"{r['correct']} of {r['of']}" if r else "n/a" for r in refusal.values()])
    ops = {name: config["operations"] for name, config in configs.items()}
    row("latency p50 / p95 (ms)", [f"{o['latency_ms_p50']:,} / {o['latency_ms_p95']:,}" for o in ops.values()])
    row("LLM calls per query (mean)", [f"{o['llm_calls_mean']}" for o in ops.values()])
    row("tokens per query (mean in / out)", [f"{o['tokens_mean']['input']:,} / {o['tokens_mean']['output']:,}" for o in ops.values()])
    row("rewrite loops (count of cases)", [", ".join(f"{k}: {v}" for k, v in o["loops"].items()) for o in ops.values()])
    row("contexts the judge saw per case", [f"{max(config['contexts_per_case'])} max (limit {config['judge_max_contexts']})" for config in configs.values()])
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
