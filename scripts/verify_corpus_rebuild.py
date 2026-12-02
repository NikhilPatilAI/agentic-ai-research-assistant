"""Check that a rebuilt corpus is identical to the one the benchmarks were labelled on.

Compares the rebuilt manifest's statistics with the committed manifest, checks that every
labelled chunk ID in benchmarks/corpus/retrieval_queries.jsonl sits at its recorded row, and
records sha256 hashes. Writes benchmarks/results/corpus_rebuild_check_<UTC>.json.

    python scripts/verify_corpus_rebuild.py --rebuilt-dir /path/to/rebuilt/corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

STATS = (
    "documents_processed", "documents_skipped", "chunks_created", "unique_chunks", "duplicate_chunks_removed",
    "total_tokens", "average_tokens_per_chunk", "median_tokens_per_chunk", "minimum_tokens", "maximum_tokens",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--committed-dir", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument("--rebuilt-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    committed = json.loads((args.committed_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    rebuilt = json.loads((args.rebuilt_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    stats = {key: {"committed": committed.get(key), "rebuilt": rebuilt.get(key), "match": committed.get(key) == rebuilt.get(key)} for key in STATS}

    rows = [json.loads(line)["chunk_id"] for line in (args.rebuilt_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = [json.loads(line) for line in (args.committed_dir / "retrieval_queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [(row, chunk) for item in queries for row, chunk in zip(item["source_row_indexes"], item["relevant_chunk_ids"])]
    matched = sum(1 for row, chunk in labels if row < len(rows) and rows[row] == chunk)
    queries_identical = (args.committed_dir / "retrieval_queries.jsonl").read_bytes() == (args.rebuilt_dir / "retrieval_queries.jsonl").read_bytes()

    now = datetime.now(timezone.utc)
    result = {
        "check": "corpus_rebuild",
        "checked_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "source": f"{committed.get('dataset_name')} {committed.get('dataset_version')} (Hugging Face, streamed, shuffled with seed 42)",
        "manifest_stats": stats,
        "all_stats_match": all(item["match"] for item in stats.values()),
        "labelled_chunk_ids": {"matched": matched, "of": len(labels)},
        "retrieval_queries_byte_identical": queries_identical,
        "rebuilt_chunks_sha256": sha256(args.rebuilt_dir / "chunks.jsonl"),
        "committed_queries_sha256": sha256(args.committed_dir / "retrieval_queries.jsonl"),
        "verdict": "identical" if all(item["match"] for item in stats.values()) and matched == len(labels) and queries_identical else "different",
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    target = args.results_dir / f"corpus_rebuild_check_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("all_stats_match", "labelled_chunk_ids", "retrieval_queries_byte_identical", "verdict")}, indent=2))
    print(f"wrote {target}")
    return 0 if result["verdict"] == "identical" else 1


if __name__ == "__main__":
    raise SystemExit(main())
