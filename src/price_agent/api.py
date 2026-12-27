"""FastAPI service of the agent.

    uvicorn price_agent.api:app --port 8080
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from . import settings, tracing
from .agent import LLMUnavailable, answer
from .retrieval import index

log = logging.getLogger(__name__)


class Question(BaseModel):
    # The guardrail refuses questions above 600 characters; this hard limit only protects the parser.
    question: str = Field(min_length=1, max_length=10_000,
                          examples=["Which price tier is a phone with 3 GB of RAM and a 1500 mAh battery?"])


class Answer(BaseModel):
    answer: str
    outcome: str
    refused: Optional[str]
    sources: list
    tool_calls: list
    usage: dict
    latency_seconds: float
    trace_id: Optional[str]


@asynccontextmanager
async def lifespan(_: FastAPI):
    index()  # build the retrieval index before the pod is ready
    tracing.start()
    yield


app = FastAPI(title="Yarmouk Phones assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Can the agent answer now? For people and CI; the Kubernetes probe uses /health (see k8s/llm/agent.yaml)."""
    model = settings.llm_model()
    try:
        response = httpx.get(settings.llm_base_url() + "/models", timeout=3)
        response.raise_for_status()
        catalog = response.json()
    except httpx.HTTPError as error:
        raise HTTPException(503, "The LLM server is not reachable") from error
    except ValueError as error:
        raise HTTPException(503, "The LLM server returned an invalid model list") from error

    models = catalog.get("data") if isinstance(catalog, dict) else None
    if not isinstance(models, list):
        raise HTTPException(503, "The LLM server returned an invalid model list")
    # Ollama advertises untagged model names with the default :latest tag.
    accepted = [model]
    if ":" not in model.rsplit("/", 1)[-1]:
        accepted.append(f"{model}:latest")
    # Prefer an exact ID if the server advertises both spellings in any order.
    for candidate in accepted:
        if any(isinstance(item, dict) and item.get("id") == candidate for item in models):
            return {"status": "ready", "model": model, "resolved_model": candidate}
    raise HTTPException(503, f"Configured model {model} is missing from the LLM server")


@app.post("/ask", response_model=Answer)
def ask(body: Question) -> dict:
    try:
        return answer(body.question)
    except LLMUnavailable as error:
        log.error("LLM call failed: %s", error)
        raise HTTPException(503, "The language model is not available. Please try again later.") from error


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
