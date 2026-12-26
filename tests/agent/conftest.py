import json
from types import SimpleNamespace as NS

import pytest


class FakeLLM:
    """The call shape of the OpenAI client, with scripted replies: text, or a dict of tool arguments."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        calls = None
        if isinstance(reply, dict):
            calls = [NS(id="call_1", function=NS(name="predict_price_tier", arguments=json.dumps(reply)))]
            reply = None
        return NS(choices=[NS(message=NS(content=reply, tool_calls=calls))],
                  usage=NS(prompt_tokens=100, completion_tokens=10))


@pytest.fixture()
def fake_llm():
    return FakeLLM


@pytest.fixture()
def price_api(monkeypatch):
    """Route the tool's HTTP call to the real Part 1 app, in process."""
    import httpx
    from fastapi.testclient import TestClient

    from mobile_price.api import create_app
    from price_agent import tool

    with TestClient(create_app()) as client:
        seen = []

        def post(url, json, headers):
            seen.append({"url": url, "json": json, "headers": headers})
            reply = client.post("/predict", json=json, headers=headers)
            return httpx.Response(reply.status_code, json=reply.json(), request=httpx.Request("POST", url))

        monkeypatch.setattr(tool.http, "post", post)
        yield seen
