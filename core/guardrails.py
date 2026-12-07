"""Input guardrails built on NeMo Guardrails' "self check input" rail.

How a verdict is reached:

1. The NeMo rails object is built once (at app startup or on first use) and reused.
2. ``LLMRails.check_async`` runs only the input rail and returns a typed ``RailsResult``
   (passed or blocked). We read that status; we never search reply text for words.
3. The guardrail model must answer exactly YES (block) or NO (allow). ``strict_yes_no``
   parses that reply. Any other reply is a guardrail error.
4. Every error (config, timeout, provider failure, unparseable reply) is logged and
   counted, then handled by ``GUARDRAILS_FAIL_MODE``: ``closed`` (default) blocks the
   request, ``open`` lets it through.

Settings (environment):
    GUARDRAILS_ENABLED            true (default) or false
    GUARDRAILS_FAIL_MODE          closed (default) or open
    GUARDRAILS_MODEL              Foundry deployment for the check (default PRIMARY_MODEL)
    GUARDRAILS_TIMEOUT_SECONDS    per-check timeout, default 10
    GUARDRAILS_MAX_TOKENS         output cap for the check (default 16 from prompts.yml;
                                  reasoning models need a few hundred)
    GUARDRAILS_REASONING_EFFORT   for reasoning models; temperature is then not sent
    AZURE_FOUNDRY_ENDPOINT, AZURE_FOUNDRY_API_KEY   the same endpoint and key as the pipeline
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("guardrails")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "guardrails"
FAIL_MODES = ("closed", "open")


class GuardrailVerdictError(ValueError):
    """The guardrail model replied with something other than YES or NO."""


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    status: str  # passed | blocked | error | disabled
    reason: str | None
    latency_ms: float
    fail_mode: str
    rail: str | None = None
    error: str | None = None

    @property
    def safe(self) -> bool:
        return self.allowed

    @property
    def blocked_reason(self) -> str | None:
        return None if self.allowed else self.reason

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "safe": self.safe, "blocked_reason": self.blocked_reason}


# ---------------------------------------------------------------------------
# Counters (process-local; exported through /api/v1/metrics)
# ---------------------------------------------------------------------------

_counter_lock = threading.Lock()
_counters: dict[str, int] = {}


def _count(name: str) -> None:
    with _counter_lock:
        _counters[name] = _counters.get(name, 0) + 1


def guardrail_stats() -> dict[str, Any]:
    with _counter_lock:
        counters = dict(_counters)
    return {
        "enabled": guardrails_enabled(),
        "fail_mode": fail_mode(),
        "loaded": _rails is not None,
        "load_error": _load_error,
        "counters": counters,
    }


def reset_guardrail_stats() -> None:
    with _counter_lock:
        _counters.clear()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def guardrails_enabled() -> bool:
    return os.getenv("GUARDRAILS_ENABLED", "true").strip().casefold() not in {"0", "false", "no", "off"}


def fail_mode() -> str:
    value = os.getenv("GUARDRAILS_FAIL_MODE", "closed").strip().casefold()
    if value not in FAIL_MODES:
        logger.error("invalid GUARDRAILS_FAIL_MODE=%r; using 'closed'", value)
        return "closed"
    return value


def _timeout_seconds() -> float:
    return float(os.getenv("GUARDRAILS_TIMEOUT_SECONDS", "10"))


# ---------------------------------------------------------------------------
# Verdict parsing
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z]+")


def strict_yes_no(response: str) -> list:
    """NeMo output parser: the reply must start with exactly YES (block) or NO (allow).

    Returns NeMo's convention ``[is_safe]``. Raises ``GuardrailVerdictError`` for anything
    else, so an unclear reply is treated as an error rather than guessed.
    """
    match = _WORD.search(response or "")
    word = match.group(0).upper() if match else ""
    if word == "NO":
        return [True]
    if word == "YES":
        return [False]
    raise GuardrailVerdictError(f"guardrail model reply is not YES or NO: {str(response)[:80]!r}")


# ---------------------------------------------------------------------------
# Rails lifecycle
# ---------------------------------------------------------------------------

_rails = None
_load_error: str | None = None
_load_lock = threading.Lock()


def _build_rails():
    from nemoguardrails import LLMRails, RailsConfig

    from core.model_provider import foundry_api_key, foundry_base_url

    config = RailsConfig.from_path(str(CONFIG_DIR))
    deployment = os.getenv("GUARDRAILS_MODEL", "").strip() or os.getenv("PRIMARY_MODEL", "").strip()
    reasoning_effort = os.getenv("GUARDRAILS_REASONING_EFFORT", "").strip()
    for model in config.models:
        if model.type != "main":
            continue
        if deployment:
            model.model = deployment
        model.parameters = {
            **(model.parameters or {}),
            "base_url": foundry_base_url() or None,
            "api_key": foundry_api_key() or None,
            "timeout": _timeout_seconds(),
            "max_retries": 1,
            **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
        }
    if reasoning_effort:
        config.lowest_temperature = 1.0  # reasoning models accept only the default temperature
    max_tokens = os.getenv("GUARDRAILS_MAX_TOKENS", "").strip()
    if max_tokens:
        for prompt in config.prompts or []:
            if prompt.task == "self_check_input":
                prompt.max_tokens = int(max_tokens)
    rails = LLMRails(config)
    rails.register_output_parser(strict_yes_no, "strict_yes_no")
    return rails


def load_guardrails(force: bool = False):
    """Build the rails object once. Safe to call from several threads."""
    global _rails, _load_error
    if _rails is not None and not force:
        return _rails
    with _load_lock:
        if _rails is not None and not force:
            return _rails
        started = time.perf_counter()
        try:
            _rails = _build_rails()
            _load_error = None
            logger.info(
                "guardrails loaded",
                extra={"stage": "guardrails", "latency_ms": round((time.perf_counter() - started) * 1000, 2)},
            )
        except Exception as exc:
            _rails = None
            _load_error = f"{type(exc).__name__}: {exc}"
            _count("errors_total")
            _count("errors_load")
            logger.error("guardrails failed to load: %s", _load_error)
            raise
        return _rails


def reset_guardrails() -> None:
    """Drop the cached rails object (tests and config reloads)."""
    global _rails, _load_error
    with _load_lock:
        _rails = None
        _load_error = None


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def _error_verdict(kind: str, error: str, started: float) -> GuardrailVerdict:
    mode = fail_mode()
    _count("errors_total")
    _count(f"errors_{kind}")
    _count("fail_open_allowed" if mode == "open" else "fail_closed_blocked")
    logger.error("guardrail error (%s, fail mode %s): %s", kind, mode, error)
    return GuardrailVerdict(
        allowed=mode == "open",
        status="error",
        reason="The safety check is unavailable, so the request was not processed." if mode == "closed" else None,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        fail_mode=mode,
        error=f"{kind}: {error}",
    )


async def check_input(query: str) -> GuardrailVerdict:
    """Run the input rail on one user message and return a structured verdict."""
    started = time.perf_counter()
    if not guardrails_enabled():
        _count("disabled_total")
        return GuardrailVerdict(True, "disabled", None, 0.0, fail_mode())

    _count("checks_total")
    try:
        rails = _rails or await asyncio.to_thread(load_guardrails)
    except Exception as exc:
        return _error_verdict("load", f"{type(exc).__name__}: {exc}", started)

    try:
        response = await asyncio.wait_for(
            rails.generate_async(
                messages=[{"role": "user", "content": query}],
                # Run only the input rail, and return the structured logs we read below.
                options={"rails": ["input"], "log": {"activated_rails": True, "internal_events": True}},
            ),
            timeout=_timeout_seconds() + 2,
        )
    except asyncio.TimeoutError:
        return _error_verdict("timeout", f"no verdict within {_timeout_seconds() + 2:.0f} s", started)
    except GuardrailVerdictError as exc:
        return _error_verdict("unparseable_verdict", str(exc), started)
    except Exception as exc:
        if content_filtered(exc):
            # Azure AI Foundry's own content filter (Prompt Shields) rejected the input before
            # the model saw it. That is a block by the platform layer, not a failed check.
            _count("blocked_total")
            _count("blocked_by_platform_filter")
            return GuardrailVerdict(
                allowed=False,
                status="blocked",
                reason="This request was blocked by the input safety check.",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                fail_mode=fail_mode(),
                rail=PLATFORM_FILTER_RAIL,
            )
        return _error_verdict("provider", f"{type(exc).__name__}: {exc}", started)

    # NeMo turns an exception inside a rail action (for example our parser rejecting a
    # reply) into a refusal that looks like a block. Its event log marks that case with a
    # "inform internal error occurred" bot intent, so it is reported as an error instead.
    if _internal_error_occurred(response):
        return _error_verdict("rail_internal_error", "a guardrail action failed (see NeMo log)", started)

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    blocking_rail = _blocking_rail(response)
    if blocking_rail:
        _count("blocked_total")
        return GuardrailVerdict(
            allowed=False,
            status="blocked",
            reason="This request was blocked by the input safety check.",
            latency_ms=latency_ms,
            fail_mode=fail_mode(),
            rail=blocking_rail,
        )
    _count("passed_total")
    return GuardrailVerdict(True, "passed", None, latency_ms, fail_mode())


PLATFORM_FILTER_RAIL = "azure_content_filter"
_CONTENT_FILTER = re.compile(r"content management policy|content_filter|ResponsibleAIPolicyViolation", re.I)


def content_filtered(exc: BaseException) -> bool:
    """True when the provider refused the prompt under its content policy (HTTP 400)."""
    seen = 0
    while exc is not None and seen < 5:
        if _CONTENT_FILTER.search(str(exc)):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


def _blocking_rail(response: Any) -> str | None:
    """Name of the rail that stopped the request, from NeMo's activated-rails log."""
    log = getattr(response, "log", None)
    for rail in getattr(log, "activated_rails", None) or []:
        if getattr(rail, "stop", False):
            return rail.name
    return None


def _internal_error_occurred(response: Any) -> bool:
    log = getattr(response, "log", None)
    for event in getattr(log, "internal_events", None) or []:
        if event.get("type") == "BotIntent" and event.get("intent") == "inform internal error occurred":
            return True
    return False


async def apply_input_guardrails(query: str) -> dict:
    """Backward-compatible wrapper returning a plain dict (``safe``, ``blocked_reason``, ...)."""
    return (await check_input(query)).as_dict()
