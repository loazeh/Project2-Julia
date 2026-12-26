"""Prometheus metrics of the agent. Labels never contain user text."""

from prometheus_client import Counter, Gauge, Histogram

SLOW = (0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 120)

REQUESTS = Counter("agent_requests_total", "Questions by outcome (answered, refused, degraded, error).", ["outcome"])
LATENCY = Histogram("agent_request_latency_seconds", "Time to answer one question.", buckets=SLOW)
IN_PROGRESS = Gauge("agent_requests_in_progress", "Questions being answered now (saturation).")
REFUSALS = Counter("agent_guardrail_refusals_total", "Questions refused by a guardrail.", ["reason"])
TOOL_CALLS = Counter("agent_tool_calls_total", "Tool calls by status (ok, rejected, error).", ["status"])
TOOL_LATENCY = Histogram("agent_tool_latency_seconds", "Duration of a tool call.")
LLM_REQUESTS = Counter("llm_requests_total", "LLM calls by status.", ["model", "status"])
LLM_LATENCY = Histogram("llm_request_latency_seconds", "Duration of one LLM call.", ["model"], buckets=SLOW)
PROMPT_TOKENS = Counter("llm_prompt_tokens_total", "Prompt tokens.", ["model"])
GENERATED_TOKENS = Counter("llm_generation_tokens_total", "Generated tokens.", ["model"])

for _outcome in ("answered", "refused", "degraded", "error"):  # start at 0, so rates and ratios work from the start
    REQUESTS.labels(_outcome)
for _status in ("ok", "rejected", "error"):
    TOOL_CALLS.labels(_status)
for _reason in ("too_long", "injection", "pii_email", "pii_iban", "pii_phone", "pii_card", "pii_national_id"):
    REFUSALS.labels(_reason)
