"""Model provider: Azure AI Foundry through its OpenAI-compatible v1 endpoint.

One endpoint serves every deployment in a Foundry resource, OpenAI models and others such as
DeepSeek, by deployment name. Each pipeline role can use its own deployment.

Settings (environment):
    AZURE_FOUNDRY_ENDPOINT    https://<resource>.openai.azure.com (or .services.ai.azure.com)
    AZURE_FOUNDRY_BASE_URL    full base URL, overrides the endpoint (default <endpoint>/openai/v1/)
    AZURE_FOUNDRY_API_KEY     API key (sent as a bearer token, which the v1 endpoint accepts)
    PRIMARY_MODEL             deployment name used by every role without its own setting
    ROUTER_MODEL, RESEARCH_MODEL, FACT_CHECK_MODEL, REWRITE_MODEL, SYNTHESIS_MODEL
    MODEL_TEMPERATURE         default 0.1; "none" sends no temperature (reasoning models)
    MODEL_REASONING_EFFORT    e.g. minimal, low, medium; also <ROLE>_REASONING_EFFORT
    MODEL_TIMEOUT_SECONDS, MODEL_MAX_TOKENS, MODEL_MAX_RETRIES
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator

ROLE_ENV = {
    "primary": "PRIMARY_MODEL",
    "router": "ROUTER_MODEL",
    "research": "RESEARCH_MODEL",
    "fact_check": "FACT_CHECK_MODEL",
    "rewrite": "REWRITE_MODEL",
    "synthesis": "SYNTHESIS_MODEL",
}
PROVIDER_NAME = "azure_foundry"
UNSET_MODEL = "not-configured"


@dataclass(frozen=True)
class ModelSettings:
    model: str
    temperature: float | None = 0.1
    timeout_seconds: float = 60.0
    max_tokens: int = 900
    max_retries: int = 2
    reasoning_effort: str | None = None


def foundry_base_url() -> str:
    explicit = os.getenv("AZURE_FOUNDRY_BASE_URL", "").strip()
    if explicit:
        return explicit.rstrip("/") + "/"
    endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT", "").strip().rstrip("/")
    if not endpoint:
        return ""
    return endpoint if endpoint.endswith("/openai/v1") else endpoint + "/openai/v1/"


def public_base_url(url: str | None = None) -> str:
    """The base URL with the resource name hidden, for results files and health output."""
    return re.sub(r"//[^./]+\.(services\.ai|openai)\.azure\.com", r"//<resource>.\1.azure.com", url if url is not None else foundry_base_url())


def foundry_api_key() -> str:
    return os.getenv("AZURE_FOUNDRY_API_KEY", "").strip()


class FoundryModelProvider:
    provider_name = PROVIDER_NAME

    def __init__(self, settings: ModelSettings, api_key: str, base_url: str):
        self.settings = settings
        self.model = settings.model
        self.api_key = api_key
        self.base_url = base_url
        self._client = None

    def _chat(self, **overrides: Any):
        from langchain_openai import ChatOpenAI

        if self._client is not None and not overrides:
            return self._client
        settings = {**self.settings.__dict__, **overrides}
        kwargs: dict[str, Any] = {
            "model": settings["model"],
            "api_key": self.api_key or "not-configured",
            "base_url": self.base_url or None,
            "timeout": settings["timeout_seconds"],
            "max_tokens": settings["max_tokens"],
            "max_retries": settings["max_retries"],
        }
        if settings["reasoning_effort"]:
            kwargs["reasoning_effort"] = settings["reasoning_effort"]
        elif settings["temperature"] is not None:
            kwargs["temperature"] = settings["temperature"]
        client = ChatOpenAI(**kwargs)
        if not overrides:
            self._client = client
        return client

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
        overrides = {} if self.settings.reasoning_effort else {"temperature": 0}
        return self._chat(**overrides).with_structured_output(schema, **kwargs)

    def model_metadata(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "base_url": public_base_url(self.base_url),
            "temperature": None if self.settings.reasoning_effort else self.settings.temperature,
            "reasoning_effort": self.settings.reasoning_effort,
            "timeout_seconds": self.settings.timeout_seconds,
            "max_tokens": self.settings.max_tokens,
            "max_retries": self.settings.max_retries,
        }


def _temperature(role: str) -> float | None:
    value = os.getenv(f"{role.upper()}_TEMPERATURE", os.getenv("MODEL_TEMPERATURE", "0.1")).strip()
    return None if value.casefold() in {"", "none", "default"} else float(value)


def _reasoning_effort(role: str) -> str | None:
    value = os.getenv(f"{role.upper()}_REASONING_EFFORT", os.getenv("MODEL_REASONING_EFFORT", "")).strip()
    return value or None


class ModelProviderRegistry:
    def __init__(self, providers: dict[str, FoundryModelProvider]):
        self.providers = providers

    @classmethod
    def from_env(cls) -> "ModelProviderRegistry":
        timeout = float(os.getenv("MODEL_TIMEOUT_SECONDS", "60"))
        max_tokens = int(os.getenv("MODEL_MAX_TOKENS", "900"))
        retries = int(os.getenv("MODEL_MAX_RETRIES", "2"))
        if timeout <= 0:
            raise ValueError("MODEL_TIMEOUT_SECONDS must be greater than zero")
        if max_tokens <= 0:
            raise ValueError("MODEL_MAX_TOKENS must be greater than zero")
        if retries < 0:
            raise ValueError("MODEL_MAX_RETRIES cannot be negative")
        primary = os.getenv("PRIMARY_MODEL", "").strip() or UNSET_MODEL
        api_key, base_url = foundry_api_key(), foundry_base_url()
        providers = {}
        for role, env_name in ROLE_ENV.items():
            model = os.getenv(env_name, "").strip() or primary
            settings = ModelSettings(model, _temperature(role), timeout, max_tokens, retries, _reasoning_effort(role))
            providers[role] = FoundryModelProvider(settings, api_key, base_url)
        return cls(providers)

    def for_role(self, role: str) -> FoundryModelProvider:
        return self.providers.get(role.replace("-", "_"), self.providers["primary"])


_registry: ModelProviderRegistry | None = None


def get_model_provider(role: str = "primary", reset: bool = False) -> FoundryModelProvider:
    global _registry
    if _registry is None or reset:
        _registry = ModelProviderRegistry.from_env()
    return _registry.for_role(role)


def has_model_credentials() -> bool:
    """True when an endpoint, a key and a deployment name are configured."""
    return bool(foundry_base_url() and foundry_api_key() and os.getenv("PRIMARY_MODEL", "").strip())
