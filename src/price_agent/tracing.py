"""MLflow tracing: one trace per question, with retriever, LLM and tool spans.

Tracing is on only when MLFLOW_TRACKING_URI is set, and it must never break an answer: the connection to the
tracking server is made in the background and retried, and until it works the spans do nothing.
"""

import logging
import os
import threading
import time
from contextlib import contextmanager

log = logging.getLogger(__name__)
_ready = threading.Event()


class _NoSpan:
    trace_id = None

    def set_inputs(self, value): ...
    def set_outputs(self, value): ...
    def set_attribute(self, key, value): ...


def connect(retry_seconds: float = 30) -> None:
    """Point MLflow at the tracking server. Blocks until it answers."""
    import mlflow

    while not _ready.is_set():
        try:
            mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
            mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "price-agent"))
            _ready.set()
        except Exception as error:
            log.warning("MLflow is not reachable, tracing is off for now: %s", error)
            time.sleep(retry_seconds)


def start() -> None:
    """Called once by the service."""
    if os.getenv("MLFLOW_TRACKING_URI"):
        # Fail fast: a slow tracking server must not hold up the agent.
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        threading.Thread(target=connect, daemon=True).start()


@contextmanager
def span(name: str, kind: str, inputs=None):
    """A span of kind AGENT, RETRIEVER, CHAT_MODEL or TOOL. An exception inside marks the span as an error."""
    if not _ready.is_set():
        yield _NoSpan()
        return
    import mlflow

    with mlflow.start_span(name=name, span_type=kind) as current:
        current.set_inputs(inputs)
        yield current


def set_token_usage(current, prompt: int, generated: int) -> None:
    """The attribute that MLflow reads to show and sum the tokens of a trace."""
    current.set_attribute(
        "mlflow.chat.tokenUsage",
        {"input_tokens": prompt, "output_tokens": generated, "total_tokens": prompt + generated},
    )
