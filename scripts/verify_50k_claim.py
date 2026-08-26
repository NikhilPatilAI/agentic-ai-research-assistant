"""Fail unless persisted artifacts genuinely prove the 50K claim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.scale_verify import verify_scale_claim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--minimum-chunks", type=int, default=50_000)
    args = parser.parse_args()
    evidence = verify_scale_claim(args.results_dir, args.minimum_chunks)
    print(json.dumps(evidence, indent=2))
    if not evidence["defensible"]:
        raise SystemExit("50K claim is not defensible")


if __name__ == "__main__":
    main()
