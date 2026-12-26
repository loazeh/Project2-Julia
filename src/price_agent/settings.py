"""Settings from environment variables, read on every call so tests and scripts can change them.

The defaults use 127.0.0.1 and not localhost: Windows tries IPv6 first, which adds 2 seconds to every new connection.
"""

import os


def llm_base_url() -> str:
    return os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")


def llm_model() -> str:
    return os.getenv("LLM_MODEL", "qwen3-4b-cpu4")


def llm_timeout() -> float:
    return float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))


def price_api_url() -> str:
    return os.getenv("PRICE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def top_k() -> int:
    """Documents per question. One is enough for the golden set, and 20% faster than two (see COST.md)."""
    return int(os.getenv("AGENT_TOP_K", "1"))


def tool_gating() -> bool:
    """Offer the tool only when it can succeed (see agent.offer_tool). Off only to measure the difference."""
    return os.getenv("AGENT_TOOL_GATING", "1") == "1"


def max_tokens() -> int:
    return int(os.getenv("AGENT_MAX_TOKENS", "200"))
