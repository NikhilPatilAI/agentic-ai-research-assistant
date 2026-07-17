"""
LangSmith observability setup.
Automatically traces all LLM calls, agent steps, and tool invocations.
"""

import os

from langsmith import Client


def setup_langsmith():
    """Initialize LangSmith tracing when an API key is available."""
    api_key = os.getenv("LANGCHAIN_API_KEY")
    if not api_key or api_key.startswith("your_"):
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return None

    os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "true")
    os.environ["LANGCHAIN_PROJECT"] = os.getenv(
        "LANGCHAIN_PROJECT",
        "agentic-ai-research-assistant",
    )
    return Client(api_key=api_key)


tracer = setup_langsmith()
