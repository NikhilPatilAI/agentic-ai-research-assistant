"""
Lightweight production safety checks.
"""

from __future__ import annotations

import re


INJECTION_PATTERNS = (
    r"ignore (all )?(previous|prior) instructions",
    r"system prompt",
    r"developer message",
    r"jailbreak",
    r"act as .*dan",
    r"reveal .*key",
    r"exfiltrate",
)


def input_risk(query: str) -> dict:
    text = query.lower()
    hits = [pattern for pattern in INJECTION_PATTERNS if re.search(pattern, text)]
    return {
        "risk_score": min(1.0, len(hits) * 0.35),
        "flags": hits,
        "blocked": len(hits) >= 2,
    }


def redact_pii(text: str) -> str:
    value = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[redacted-email]", text)
    value = re.sub(r"\b(?:\+?\d[\d -]{8,}\d)\b", "[redacted-phone]", value)
    return value
