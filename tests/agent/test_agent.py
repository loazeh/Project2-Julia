import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from price_agent import agent, tracing
from price_agent.api import app

QUESTION = "Which price tier is a phone with 3900 MB of RAM?"


def count(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def test_policy_question_uses_the_retrieved_context(fake_llm):
    llm = fake_llm("Within 14 days. [Source: 02_returns.md]")
    out = agent.answer("How many days do I have to return an unopened phone?", client=llm)
    assert out["outcome"] == "answered" and "02_returns.md" in out["sources"]
    assert "within 14 days for a full refund" in llm.requests[0]["messages"][1]["content"]
    assert out["usage"] == {"prompt_tokens": 100, "generated_tokens": 10, "llm_calls": 1}


def test_tool_result_goes_back_to_the_llm(fake_llm, price_api):
    llm = fake_llm({"ram_mb": 3900}, "It is in the very high cost tier.")
    out = agent.answer(QUESTION, client=llm)
    assert out["tool_calls"][0]["status"] == "ok" and out["usage"]["llm_calls"] == 2
    assert "very high cost" in llm.requests[1]["messages"][-1]["content"]


def test_tool_is_offered_only_when_the_question_gives_a_ram_size(fake_llm):
    llm = fake_llm("40%.", "Low cost.")
    agent.answer("What trade-in credit do I get for a phone that is 8 months old?", client=llm)
    agent.answer("ما فئة هاتف فيه ٥١٢ ميجابايت رام؟", client=llm)
    assert "tools" not in llm.requests[0] and "tools" in llm.requests[1]


def test_refused_question_never_reaches_the_llm(fake_llm):
    llm = fake_llm()
    before = count("agent_guardrail_refusals_total", reason="pii_phone")
    out = agent.answer("Call me on 0791234567", client=llm)
    assert out["outcome"] == "refused" and llm.requests == []
    assert count("agent_guardrail_refusals_total", reason="pii_phone") == before + 1


def test_personal_data_never_reaches_the_traces(fake_llm, monkeypatch):
    recorded = []
    real = tracing.span
    monkeypatch.setattr(tracing, "span", lambda name, kind, inputs=None: recorded.append(inputs) or real(name, kind))
    agent.answer("Call me on 0791234567", client=fake_llm())
    assert recorded and "0791234567" not in str(recorded)


def test_dead_price_api_gives_a_degraded_answer_not_a_crash(fake_llm, monkeypatch):
    monkeypatch.setenv("PRICE_API_URL", "http://127.0.0.1:9")
    before = count("agent_tool_calls_total", status="error")
    out = agent.answer(QUESTION, client=fake_llm({"ram_mb": 3900}, "The price model is not available."))
    assert out["outcome"] == "degraded"
    assert count("agent_tool_calls_total", status="error") == before + 1


def test_endless_tool_calls_stop(fake_llm, price_api):
    out = agent.answer(QUESTION, client=fake_llm(*[{"ram_mb": 3900}] * agent.MAX_ROUNDS))
    assert out["outcome"] == "degraded" and out["usage"]["llm_calls"] == agent.MAX_ROUNDS


def test_dead_llm_is_a_503_and_counts_as_an_error(monkeypatch, fake_llm):
    monkeypatch.setattr(agent, "get_client", lambda: fake_llm(ConnectionError("down")))
    before = count("agent_requests_total", outcome="error")
    with TestClient(app) as client:
        assert client.post("/ask", json={"question": "How long is the warranty?"}).status_code == 503
        assert client.get("/health").status_code == 200
    assert count("agent_requests_total", outcome="error") == before + 1


def test_api_refuses_pii_and_exposes_metrics():
    with TestClient(app) as client:
        body = client.post("/ask", json={"question": "Mail me at sara@example.com"}).json()
        text = client.get("/metrics").text
    assert body["refused"] == "pii_email" and body["tool_calls"] == []
    assert "agent_request_latency_seconds_bucket" in text


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 10_001}])
def test_bad_requests_are_rejected(payload):
    with TestClient(app) as client:
        assert client.post("/ask", json=payload).status_code == 422
