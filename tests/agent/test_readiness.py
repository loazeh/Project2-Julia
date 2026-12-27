"""A healthy process must not report a missing model as available."""

import httpx
import pytest
from fastapi.testclient import TestClient

from price_agent.api import app


@pytest.mark.parametrize("configured, advertised, expected", [
    ("shop", ["shop:latest"], 200),
    ("shop", ["other", "shop"], 200),
    ("shop", ["shop:latest", "shop"], 200),
    ("localhost:11434/team/shop", ["localhost:11434/team/shop:latest"], 200),
    ("shop", [], 503),
    ("shop", ["shop:old"], 503),
    ("shop:4b", ["shop:latest"], 503),
    ("shop:4b", ["shop:4b"], 200),
])
def test_ready_requires_configured_model(monkeypatch, configured, advertised, expected):
    monkeypatch.setenv("LLM_MODEL", configured)

    def catalog(url, timeout):
        return httpx.Response(200, json={"data": [{"id": i} for i in advertised]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", catalog)
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == expected
        assert client.get("/health").status_code == 200
        if expected == 200:
            assert response.json()["model"] == configured
            expected_id = configured if configured in advertised else f"{configured}:latest"
            assert response.json()["resolved_model"] == expected_id
        else:
            assert "resolved_model" not in response.json()


@pytest.mark.parametrize("body", ["not JSON", "{}", "[]", '{"data": [null, {"id": []}]}'])
def test_invalid_model_catalog_is_unavailable(monkeypatch, body):
    def invalid(url, timeout):
        return httpx.Response(200, text=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", invalid)
    assert TestClient(app).get("/ready").status_code == 503
