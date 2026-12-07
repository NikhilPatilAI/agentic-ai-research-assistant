"""Generate natural-language retrieval questions from random corpus chunks.

Each question must be answerable from its source chunk alone and must not copy 4 or more
consecutive words from it, so lexical overlap cannot do the retrieval for the system.

Rules applied to every candidate (rejections are logged with the reason):
- the model returns JSON {"question": ..., "answer": ...};
- the question ends with "?" and has 6 to 30 words;
- no 4 consecutive words of the question appear in the chunk (case-insensitive);
- the short answer is stated in the chunk (its words appear in the chunk);
- the answer does not appear in the question, and the question names its subject
  instead of saying "this ..." or "these ...";
- no duplicate question text.

Labels: the source chunk (chunk-level relevance) and its article (article-level relevance).
The output is a DRAFT. A person spot-checks a random sample before it is frozen by sha256.

    python scripts/generate_retrieval_questions.py --count 200 --seed 42 --model <foundry-deployment>

Provenance: the frozen set benchmarks/corpus/retrieval_questions_v2.jsonl was generated on
2026-12-01/02 with qwen/qwen3.8-27b served by Groq (see its .meta.json). The project has since
moved to Azure AI Foundry, so the default endpoint below is Foundry's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.model_provider import foundry_base_url  # noqa: E402

PROMPT_V1 = """Here is a passage from Wikipedia.

Passage:
\"\"\"{passage}\"\"\"

Write ONE question that a curious person might type into a search box, such that:
- the passage alone contains the answer, and the answer is a specific fact (a name, number, date, place, or short phrase);
- the question makes sense without seeing the passage (name the subject; never say "the passage" or "this article");
- you use your own words: do NOT copy 4 or more consecutive words from the passage;
- it is 6 to 30 words long and ends with a question mark.

Return only JSON: {{"question": "...", "answer": "short answer copied from the passage"}}"""

# v2 adds one rule after a manual review found 23 of 200 v1 questions that did not name their
# subject ("the band", "the game", a bare surname), which makes them ambiguous across the corpus.
PROMPT_V2 = PROMPT_V1.replace(
    "- the question makes sense without seeing the passage (name the subject; never say \"the passage\" or \"this article\");",
    "- the question makes sense without seeing the passage: name the subject explicitly (a person's full name, the "
    "title of a work, the name of a place, team or organization); never write \"the band\", \"the album\", "
    "\"the game\", \"the team\", \"the village\" or a bare surname, and never say \"the passage\" or \"this article\";",
)
PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2}

WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def shares_ngram(question: str, passage: str, n: int = 4) -> str | None:
    passage_words = words(passage)
    grams = {tuple(passage_words[i : i + n]) for i in range(len(passage_words) - n + 1)}
    question_words = words(question)
    for i in range(len(question_words) - n + 1):
        gram = tuple(question_words[i : i + n])
        if gram in grams:
            return " ".join(gram)
    return None


def validate(candidate: dict, passage: str, seen: set[str]) -> str | None:
    question = str(candidate.get("question", "")).strip()
    answer = str(candidate.get("answer", "")).strip()
    if not question or not answer:
        return "missing question or answer"
    if not question.endswith("?"):
        return "question does not end with ?"
    count = len(question.split())
    if not 6 <= count <= 30:
        return f"question has {count} words"
    if re.search(r"\b(passage|this article|the text|above)\b", question, re.I):
        return "question refers to the passage"
    copied = shares_ngram(question, passage)
    if copied:
        return f"copies 4 consecutive words: {copied!r}"
    answer_words = [word for word in words(answer) if len(word) > 1] or words(answer)
    passage_words = set(words(passage))
    if not answer_words or not all(word in passage_words for word in answer_words):
        return "answer not stated in the passage"
    if re.search(r"\b(this|these)\s+[a-z]", question, re.I):
        return "vague reference (this/these + noun)"
    if len(" ".join(words(answer))) >= 3 and f" {' '.join(words(answer))} " in f" {' '.join(words(question))} ":
        return "answer appears in the question"
    if question.casefold() in seen:
        return "duplicate question"
    return None


def parse_json(content: str) -> dict:
    match = re.search(r"\{.*\}", content or "", re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    return json.loads(match.group(0))


def load_previous(draft: Path, drop: set[str], reason: str) -> dict:
    """State for a top-up run. Every chunk that was ever tried (accepted, rejected or dropped
    after review, in any earlier round) counts as attempted, so a dropped chunk is never retried."""
    previous = [json.loads(line) for line in draft.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = json.loads(draft.with_suffix(".meta.json").read_text(encoding="utf-8"))
    earlier_dropped = list(meta.get("dropped_after_review", []))
    accepted, dropped = [], []
    for item in previous:
        item.setdefault("prompt_version", "v1")
        if item["qid"] in drop:
            dropped.append({**item, "drop_reason": reason or "named on the command line"})
        else:
            accepted.append(item)
    all_dropped = earlier_dropped + dropped
    attempted = {item["source_row_index"] for item in previous}
    attempted |= {item["row_index"] for item in meta.get("rejections", [])}
    attempted |= {item["source_row_index"] for item in all_dropped}
    used_documents = {item["document_id"] for item in previous} | {item["document_id"] for item in all_dropped}
    qids = [int(item["qid"][1:]) for item in previous + all_dropped]
    return {
        "accepted": accepted,
        "rejected": list(meta.get("rejections", [])),
        "dropped": all_dropped,
        "attempted_rows": attempted,
        "used_documents": used_documents,
        "next_qid": max(qids) + 1 if qids else 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("benchmarks/corpus/chunks.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/corpus/retrieval_questions_v2.draft.jsonl"))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", required=True, help="Foundry deployment name")
    parser.add_argument("--base-url", default=None, help="default: the Azure AI Foundry endpoint")
    parser.add_argument("--min-tokens", type=int, default=120, help="skip short chunks")
    parser.add_argument("--min-interval", type=float, default=2.5, help="seconds between calls (free-tier pacing)")
    parser.add_argument("--max-attempts", type=int, default=600)
    parser.add_argument("--top-up", type=Path, help="existing draft to keep; new questions fill the gaps")
    parser.add_argument("--drop", default="", help="comma-separated qids to remove from --top-up first")
    parser.add_argument("--drop-reason", default="", help="why the dropped qids were removed (recorded in the meta file)")
    parser.add_argument("--prompt-version", choices=sorted(PROMPTS), default="v1")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    eligible = [index for index, row in enumerate(rows) if int(row["metadata"].get("token_count", 0)) >= args.min_tokens]
    order = random.Random(args.seed).sample(eligible, k=min(args.max_attempts, len(eligible)))

    base_url = args.base_url or foundry_base_url()
    headers = {"Authorization": f"Bearer {os.getenv('AZURE_FOUNDRY_API_KEY') or 'proxy-injected'}"}
    accepted, rejected, seen_questions, used_documents = [], [], set(), set()
    attempted_rows: set[int] = set()
    dropped: list[dict] = []
    if args.top_up:
        state = load_previous(args.top_up, {item.strip() for item in args.drop.split(",") if item.strip()}, args.drop_reason)
        accepted, rejected, dropped = state["accepted"], state["rejected"], state["dropped"]
        attempted_rows, used_documents = state["attempted_rows"], state["used_documents"]
        seen_questions = {item["question"].casefold() for item in accepted}
        next_qid = state["next_qid"]
    else:
        next_qid = 1
    usage_tokens = 0
    with httpx.Client(headers=headers, timeout=60) as client:
        for attempt, row_index in enumerate(order, start=1):
            if len(accepted) >= args.count:
                break
            if row_index in attempted_rows:
                continue
            row = rows[row_index]
            if row["document_id"] in used_documents:
                rejected.append({"row_index": row_index, "reason": "article already used"})
                continue
            for retry in range(4):
                response = client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    json={
                        "model": args.model,
                        "messages": [{"role": "user", "content": PROMPTS[args.prompt_version].format(passage=row["content"])}],
                        "temperature": 0.2,
                        "max_tokens": 200,
                        "seed": args.seed,
                    },
                )
                if response.status_code == 429:
                    wait = float(response.headers.get("retry-after", 20))
                    print(f"  rate limited, waiting {wait:.0f} s", flush=True)
                    time.sleep(wait + 1)
                    continue
                break
            if response.status_code != 200:
                rejected.append({"row_index": row_index, "reason": f"HTTP {response.status_code}"})
                continue
            body = response.json()
            usage_tokens += int(body.get("usage", {}).get("total_tokens", 0))
            try:
                candidate = parse_json(body["choices"][0]["message"].get("content", ""))
            except Exception as exc:
                rejected.append({"row_index": row_index, "reason": f"unparseable reply: {exc}"})
                continue
            reason = validate(candidate, row["content"], seen_questions)
            if reason:
                rejected.append({"row_index": row_index, "reason": reason, "question": candidate.get("question")})
            else:
                seen_questions.add(candidate["question"].strip().casefold())
                used_documents.add(row["document_id"])
                accepted.append(
                    {
                        "qid": f"q{next_qid:03d}",
                        "question": candidate["question"].strip(),
                        "answer": candidate["answer"].strip(),
                        "source_chunk_id": row["chunk_id"],
                        "source_row_index": row_index,
                        "document_id": row["document_id"],
                        "title": row["metadata"].get("title"),
                        "prompt_version": args.prompt_version,
                    }
                )
                next_qid += 1
            print(f"  attempt {attempt}: accepted {len(accepted)}/{args.count}, rejected {len(rejected)}", flush=True)
            time.sleep(args.min_interval)

    args.output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in accepted), encoding="utf-8")
    reasons: dict[str, int] = {}
    for item in rejected:
        key = item["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "status": "draft: not frozen; needs a human spot check",
        "model": args.model,
        "seed": args.seed,
        "temperature": 0.2,
        "prompt_version": args.prompt_version,
        "prompt_sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in PROMPTS.items()},
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "min_chunk_tokens": args.min_tokens,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "rejection_reasons": reasons,
        "total_tokens_used": usage_tokens,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rejections": rejected,
        "top_up_of": str(args.top_up) if args.top_up else None,
        "dropped_after_review": dropped,
    }
    args.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: meta[key] for key in ("accepted", "rejected", "rejection_reasons", "total_tokens_used")}, indent=2))
    return 0 if len(accepted) >= args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
