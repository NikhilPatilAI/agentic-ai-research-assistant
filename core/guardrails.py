"""
NeMo Guardrails integration for responsible AI content filtering.
Prevents: harmful content, PII leakage, off-topic queries,
jailbreak attempts, and political/medical misinformation.
"""

def get_guardrails():
    """Initialize NeMo Guardrails from config directory."""
    from nemoguardrails import LLMRails, RailsConfig

    config = RailsConfig.from_path("config/guardrails/")
    rails = LLMRails(config)
    return rails


async def apply_input_guardrails(query: str) -> dict:
    """
    Check user input against guardrail rules.
    Returns: {"safe": bool, "blocked_reason": str | None}
    """
    try:
        rails = get_guardrails()
        response = await rails.generate_async(messages=[{"role": "user", "content": query}])

        blocked = "I'm sorry" in response or "cannot" in response.lower()
        return {
            "safe": not blocked,
            "blocked_reason": response if blocked else None,
        }
    except Exception:
        return {"safe": True, "blocked_reason": None}
