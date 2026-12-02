"""Configurable model-provider abstraction with Groq capability discovery."""

from __future__ import annotations

import os
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage


ROLE_ENV = {
    "primary": "PRIMARY_MODEL",
    "router": "ROUTER_MODEL",
    "research": "RESEARCH_MODEL",
    "fact_check": "FACT_CHECK_MODEL",
    "rewrite": "REWRITE_MODEL",
    "synthesis": "SYNTHESIS_MODEL",
    "ab_test_a": "AB_TEST_MODEL_A",
    "ab_test_b": "AB_TEST_MODEL_B",
}


@dataclass(frozen=True)
class ModelSettings:
    model: str
    temperature: float = 0.1
    timeout_seconds: float = 60.0
    max_tokens: int = 900
    max_retries: int = 2


class GroqModelProvider:
    provider_name = "groq"

    def __init__(self, settings: ModelSettings, api_key: str):
        self.settings = settings
        self.model = settings.model
        self.api_key = api_key
        self._client: ChatGroq | None = None

    def _chat(self, **overrides: Any) -> ChatGroq:
        if overrides:
            settings = {**self.settings.__dict__, **overrides}
            return ChatGroq(
                model=settings["model"],
                api_key=self.api_key,
                temperature=settings["temperature"],
                timeout=settings["timeout_seconds"],
                max_tokens=settings["max_tokens"],
                max_retries=settings["max_retries"],
            )
        if self._client is None:
            self._client = ChatGroq(
                model=self.model,
                api_key=self.api_key,
                temperature=self.settings.temperature,
                timeout=self.settings.timeout_seconds,
                max_tokens=self.settings.max_tokens,
                max_retries=self.settings.max_retries,
            )
        return self._client

    def invoke(self, messages: Any, **kwargs: Any):
        return self._chat(**kwargs).invoke(messages)

    async def ainvoke(self, messages: Any, **kwargs: Any):
        return await self._chat(**kwargs).ainvoke(messages)

    async def astream(self, messages: Any, **kwargs: Any) -> AsyncIterator[str]:
        async for chunk in self._chat(**kwargs).astream(messages):
            content = getattr(chunk, "content", chunk)
            if content:
                yield str(content)

    def bind_tools(self, tools: Any, **kwargs: Any):
        """Chat model that may answer with tool calls (OpenAI-style function calling)."""
        return self._chat().bind_tools(tools, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any):
        """Chat model whose reply is parsed into ``schema`` via function calling."""
        return self._chat(temperature=0).with_structured_output(schema, **kwargs)

    async def health_check(self) -> dict:
        try:
            models = await self.discover_models()
            return {
                "provider": self.provider_name,
                "model": self.model,
                "status": "ready" if self.model in models else "invalid_model",
                "available": self.model in models,
            }
        except Exception as exc:
            return {
                "provider": self.provider_name,
                "model": self.model,
                "status": "unreachable",
                "available": False,
                "detail": f"{type(exc).__name__}: {exc}",
            }

    async def discover_models(self) -> list[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        timeout = httpx.Timeout(self.settings.timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
            response.raise_for_status()
        return sorted(item["id"] for item in response.json().get("data", []) if item.get("id"))

    def model_metadata(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "temperature": self.settings.temperature,
            "timeout_seconds": self.settings.timeout_seconds,
            "max_tokens": self.settings.max_tokens,
            "max_retries": self.settings.max_retries,
        }


class OpenRouterModelProvider:
    """OpenAI-compatible OpenRouter provider without changing Groq defaults."""

    provider_name = "openrouter"

    def __init__(self, settings: ModelSettings, api_key: str):
        self.settings = settings
        self.model = settings.model
        self.api_key = api_key
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self._client = None

    def _chat(self, **overrides: Any):
        from langchain_openai import ChatOpenAI

        settings = {**self.settings.__dict__, **overrides}
        if overrides or self._client is None:
            json_mode_env = (
                "ORCAROUTER_JSON_MODE"
                if self.provider_name == "orcarouter"
                else "OPENROUTER_JSON_MODE"
            )
            json_mode = os.getenv(json_mode_env, "false").casefold() in {
                "1",
                "true",
                "yes",
                "on",
            }
            client = ChatOpenAI(
                model=settings["model"],
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=settings["temperature"],
                timeout=settings["timeout_seconds"],
                max_tokens=settings["max_tokens"],
                max_retries=settings["max_retries"],
                default_headers=(
                    {
                        "HTTP-Referer": os.getenv(
                            "OPENROUTER_HTTP_REFERER", "https://localhost"
                        ),
                        "X-Title": os.getenv(
                            "OPENROUTER_APP_TITLE", "Agentic AI Research Assistant"
                        ),
                    }
                    if self.provider_name == "openrouter"
                    else None
                ),
                model_kwargs=(
                    {"response_format": {"type": "json_object"}} if json_mode else {}
                ),
                extra_body=(
                    {"reasoning": {"effort": "none"}}
                    if json_mode and self.provider_name == "openrouter"
                    else (
                        {"reasoning_effort": "none"}
                        if json_mode and self.provider_name == "orcarouter"
                        else None
                    )
                ),
            )
            if overrides:
                return client
            self._client = client
        return self._client

    def invoke(self, messages: Any, **kwargs: Any):
        return self._chat(**kwargs).invoke(messages)

    async def ainvoke(self, messages: Any, **kwargs: Any):
        return await self._chat(**kwargs).ainvoke(messages)

    async def astream(self, messages: Any, **kwargs: Any) -> AsyncIterator[str]:
        async for chunk in self._chat(**kwargs).astream(messages):
            content = getattr(chunk, "content", chunk)
            if content:
                yield str(content)

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self._chat().bind_tools(tools, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any):
        return self._chat(temperature=0).with_structured_output(schema, **kwargs)

    async def discover_models(self) -> list[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        timeout = httpx.Timeout(self.settings.timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{self.base_url.rstrip('/')}/models", headers=headers)
            response.raise_for_status()
        return sorted(item["id"] for item in response.json().get("data", []) if item.get("id"))

    async def health_check(self) -> dict:
        try:
            models = await self.discover_models()
            return {
                "provider": self.provider_name,
                "model": self.model,
                "status": "ready" if self.model in models else "invalid_model",
                "available": self.model in models,
            }
        except Exception as exc:
            return {
                "provider": self.provider_name,
                "model": self.model,
                "status": "unreachable",
                "available": False,
                "detail": f"{type(exc).__name__}: {exc}",
            }

    def model_metadata(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "temperature": self.settings.temperature,
            "timeout_seconds": self.settings.timeout_seconds,
            "max_tokens": self.settings.max_tokens,
            "max_retries": self.settings.max_retries,
        }


class OrcaRouterModelProvider(OpenRouterModelProvider):
    """OpenCode's configured OrcaRouter OpenAI-compatible provider."""

    provider_name = "orcarouter"

    def __init__(self, settings: ModelSettings, api_key: str):
        super().__init__(settings, api_key)
        self.base_url = os.getenv(
            "ORCAROUTER_BASE_URL", "https://api.orcarouter.ai/v1"
        )


class OpenCodeCLIModelProvider:
    """Use OpenCode's built-in free models through the installed native CLI."""

    provider_name = "opencode"

    def __init__(self, settings: ModelSettings, api_key: str = ""):
        del api_key
        self.settings = settings
        self.model = settings.model
        configured = os.getenv("OPENCODE_CLI_PATH", "").strip()
        bundled = Path(os.getenv("APPDATA", "")) / Path(
            "npm/node_modules/opencode-ai/bin/opencode.exe"
        )
        discovered = shutil.which("opencode.exe") or shutil.which("opencode")
        self.executable = configured or (str(bundled) if bundled.exists() else discovered)

    @staticmethod
    def _prompt(messages: Any) -> str:
        if isinstance(messages, str):
            return messages
        parts = []
        for message in messages:
            role = getattr(message, "type", None) or getattr(message, "role", "user")
            content = getattr(message, "content", message)
            parts.append(f"{role}:\n{content}")
        return "\n\n".join(parts)

    def _run(self, messages: Any) -> AIMessage:
        if not self.executable:
            raise RuntimeError("OpenCode executable was not found")
        server_url = os.getenv("OPENCODE_SERVER_URL", "").strip().rstrip("/")
        if server_url:
            return self._run_server(server_url, messages)
        command = [
            self.executable,
            "run",
            "--pure",
            "--format",
            "json",
            "--model",
            self.model,
        ]
        command.append(self._prompt(messages))
        completed = subprocess.run(
            command,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.settings.timeout_seconds,
            check=False,
        )
        texts = []
        for line in completed.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            part = event.get("part") or {}
            if event.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
        content = "".join(texts).strip()
        if completed.returncode != 0 or not content:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"OpenCode CLI failed with exit {completed.returncode}: {detail[:1000]}"
            )
        return AIMessage(content=content)

    def _run_server(self, server_url: str, messages: Any) -> AIMessage:
        retries = max(0, int(os.getenv("OPENCODE_SERVER_RETRIES", "2")))
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return self._run_server_once(server_url, messages)
            except (RuntimeError, httpx.HTTPError) as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 4))
        assert last_error is not None
        raise last_error

    def _run_server_once(self, server_url: str, messages: Any) -> AIMessage:
        provider_id, separator, model_id = self.model.partition("/")
        if not separator:
            raise RuntimeError("OpenCode model must use provider/model format")
        timeout = httpx.Timeout(self.settings.timeout_seconds)
        session_id = None
        with httpx.Client(timeout=timeout) as client:
            try:
                created = client.post(
                    f"{server_url}/session", json={"title": "RAG evaluation"}
                )
                created.raise_for_status()
                session_id = created.json()["id"]
                response = client.post(
                    f"{server_url}/session/{session_id}/message",
                    json={
                        "model": {"providerID": provider_id, "modelID": model_id},
                        "parts": [{"type": "text", "text": self._prompt(messages)}],
                        "format": {"type": "text"},
                    },
                )
                response.raise_for_status()
                payload = response.json()
                content = "".join(
                    part.get("text", "")
                    for part in payload.get("parts", [])
                    if part.get("type") == "text"
                ).strip()
                if not content:
                    raise RuntimeError("OpenCode server returned no text content")
                return AIMessage(content=content)
            finally:
                if session_id:
                    try:
                        client.delete(f"{server_url}/session/{session_id}")
                    except httpx.HTTPError:
                        pass

    def invoke(self, messages: Any, **kwargs: Any):
        del kwargs
        return self._run(messages)

    async def ainvoke(self, messages: Any, **kwargs: Any):
        import asyncio

        del kwargs
        return await asyncio.to_thread(self._run, messages)

    async def astream(self, messages: Any, **kwargs: Any) -> AsyncIterator[str]:
        response = await self.ainvoke(messages, **kwargs)
        if response.content:
            yield str(response.content)

    async def discover_models(self) -> list[str]:
        if not self.executable:
            return []
        completed = subprocess.run(
            [self.executable, "models", "opencode"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.settings.timeout_seconds,
            check=False,
        )
        if completed.returncode != 0:
            return []
        return sorted(line.strip() for line in completed.stdout.splitlines() if line.strip())

    async def health_check(self) -> dict:
        models = await self.discover_models()
        return {
            "provider": self.provider_name,
            "model": self.model,
            "status": "ready" if self.model in models else "invalid_model",
            "available": self.model in models,
        }

    def model_metadata(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "transport": "opencode-cli",
            "timeout_seconds": self.settings.timeout_seconds,
        }


class ModelProviderRegistry:
    def __init__(self, providers: dict[str, Any]):
        self.providers = providers

    @classmethod
    def from_env(cls, validate_remote: bool = False) -> "ModelProviderRegistry":
        del validate_remote  # Remote capability checks are explicit and async.
        provider_name = os.getenv("MODEL_PROVIDER", "groq").strip().casefold()
        if provider_name not in {"groq", "openrouter", "orcarouter", "opencode"}:
            raise ValueError(
                "MODEL_PROVIDER must be 'groq', 'openrouter', 'orcarouter', or 'opencode'"
            )
        if provider_name == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
            primary = (
                os.getenv("PRIMARY_MODEL")
                or os.getenv("OPENROUTER_MODEL")
                or "openrouter/free"
            )
            provider_class = OpenRouterModelProvider
        elif provider_name == "orcarouter":
            api_key = os.getenv("ORCAROUTER_API_KEY", "").strip()
            primary = (
                os.getenv("PRIMARY_MODEL")
                or os.getenv("ORCAROUTER_MODEL")
                or "deepseek/deepseek-v4-pro-free"
            )
            provider_class = OrcaRouterModelProvider
        elif provider_name == "opencode":
            api_key = ""
            primary = (
                os.getenv("PRIMARY_MODEL")
                or os.getenv("OPENCODE_MODEL")
                or "opencode/nemotron-3.5-lightning-free"
            )
            provider_class = OpenCodeCLIModelProvider
        else:
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            primary = (
                os.getenv("PRIMARY_MODEL")
                or os.getenv("GROQ_MODEL")
                or "qwen/qwen3.8-27b"
            )
            provider_class = GroqModelProvider
        timeout = float(os.getenv("MODEL_TIMEOUT_SECONDS", "60"))
        # Groq's free tier rejects any request asking for more than 1,000 output tokens per
        # minute on qwen3.8-27b, so the default stays below that.
        max_tokens = int(os.getenv("MODEL_MAX_TOKENS", "900"))
        retries = int(os.getenv("MODEL_MAX_RETRIES", "2"))
        if timeout <= 0:
            raise ValueError("MODEL_TIMEOUT_SECONDS must be greater than zero")
        if max_tokens <= 0:
            raise ValueError("MODEL_MAX_TOKENS must be greater than zero")
        if retries < 0:
            raise ValueError("MODEL_MAX_RETRIES cannot be negative")
        if not api_key:
            api_key = "not-configured"

        providers = {}
        for role, env_name in ROLE_ENV.items():
            model = os.getenv(env_name) or primary
            temperature = float(
                os.getenv(f"{role.upper()}_TEMPERATURE", os.getenv("MODEL_TEMPERATURE", "0.1"))
            )
            if not model.strip():
                raise ValueError(f"{env_name} cannot be empty")
            providers[role] = provider_class(
                ModelSettings(model.strip(), temperature, timeout, max_tokens, retries),
                api_key,
            )
        return cls(providers)

    def for_role(self, role: str) -> Any:
        normalized = role.replace("-", "_")
        return self.providers.get(normalized, self.providers["primary"])


_registry: ModelProviderRegistry | None = None


def get_model_provider(role: str = "primary", reset: bool = False) -> Any:
    global _registry
    if _registry is None or reset:
        _registry = ModelProviderRegistry.from_env()
    return _registry.for_role(role)


def has_model_credentials() -> bool:
    provider = os.getenv("MODEL_PROVIDER", "groq").strip().casefold()
    if provider == "openrouter":
        return bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    if provider == "orcarouter":
        return bool(os.getenv("ORCAROUTER_API_KEY", "").strip())
    if provider == "opencode":
        bundled = Path(os.getenv("APPDATA", "")) / Path(
            "npm/node_modules/opencode-ai/bin/opencode.exe"
        )
        return bool(
            os.getenv("OPENCODE_CLI_PATH", "").strip()
            or bundled.exists()
            or shutil.which("opencode.exe")
            or shutil.which("opencode")
        )
    return bool(os.getenv("GROQ_API_KEY", "").strip())
