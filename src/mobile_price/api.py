"""FastAPI inference service for mobile price classification."""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from .config import Config
from .drift import DriftMonitor
from .predict import load_model, predict_dataframe, predict_one


class PhoneFeatures(BaseModel):
    """Input hardware specifications for a single mobile phone."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "battery_power": 1043,
                "blue": 1,
                "clock_speed": 1.8,
                "dual_sim": 1,
                "fc": 14,
                "four_g": 0,
                "int_memory": 5,
                "m_dep": 0.1,
                "mobile_wt": 193,
                "n_cores": 3,
                "pc": 16,
                "px_height": 226,
                "px_width": 1412,
                "ram": 3476,
                "sc_h": 12,
                "sc_w": 7,
                "talk_time": 2,
                "three_g": 0,
                "touch_screen": 1,
                "wifi": 0,
            }
        }
    )

    battery_power: int = Field(..., ge=200, le=10000, description="Battery capacity (mAh)")
    blue: int = Field(..., ge=0, le=1, description="Bluetooth support (0/1)")
    clock_speed: float = Field(..., ge=0.1, le=5.0, description="Processor speed (GHz)")
    dual_sim: int = Field(..., ge=0, le=1, description="Dual SIM support (0/1)")
    fc: int = Field(..., ge=0, le=100, description="Front camera megapixels")
    four_g: int = Field(..., ge=0, le=1, description="4G support (0/1)")
    int_memory: int = Field(..., ge=1, le=2048, description="Internal memory (GB)")
    m_dep: float = Field(..., ge=0.05, le=2.0, description="Mobile depth (cm)")
    mobile_wt: int = Field(..., ge=40, le=500, description="Mobile weight (g)")
    n_cores: int = Field(..., ge=1, le=32, description="Number of processor cores")
    pc: int = Field(..., ge=0, le=250, description="Primary camera megapixels")
    px_height: int = Field(..., ge=0, le=5000, description="Pixel resolution height")
    px_width: int = Field(..., ge=100, le=5000, description="Pixel resolution width")
    ram: int = Field(..., ge=128, le=32768, description="RAM (MB)")
    sc_h: int = Field(..., ge=1, le=40, description="Screen height (cm)")
    sc_w: int = Field(..., ge=0, le=40, description="Screen width (cm)")
    talk_time: int = Field(..., ge=1, le=100, description="Longest battery talk time (hours)")
    three_g: int = Field(..., ge=0, le=1, description="3G support (0/1)")
    touch_screen: int = Field(..., ge=0, le=1, description="Touch screen support (0/1)")
    wifi: int = Field(..., ge=0, le=1, description="WiFi support (0/1)")


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probabilities: Dict[str, float]
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    items: List[PhoneFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    count: int
    latency_ms: float


class _ServiceMetrics:
    """Prometheus metrics for one application instance (its own registry, so tests do not share state)."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "mobile_price_requests_total", "HTTP requests.", ["path", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "mobile_price_request_latency_seconds", "HTTP request latency in seconds.", ["path"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5), registry=self.registry,
        )
        self.predictions = Counter(
            "mobile_price_predictions_total", "Predicted mobile price labels.", ["label"], registry=self.registry
        )
        self.drift = Gauge(
            "mobile_price_feature_drift_psi", "PSI of recent inputs against the training data.", ["feature"],
            registry=self.registry,
        )

    def record_labels(self, labels: List[str]) -> None:
        for label in labels:
            self.predictions.labels(label).inc()

    def to_prometheus(self, drift_scores: Dict[str, float]) -> bytes:
        for feature, score in drift_scores.items():
            self.drift.labels(feature).set(score)
        return generate_latest(self.registry)


def _extract_probabilities(row: dict, label_names: dict) -> Dict[str, float]:
    probs: Dict[str, float] = {}
    for cls_id, label_name in label_names.items():
        key = f"prob_{cls_id}"
        if key in row:
            probs[str(label_name)] = round(float(row[key]), 6)
    return probs


def _load_json_if_exists(path) -> Optional[dict]:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _load_runtime_artifacts(app: FastAPI, cfg: Config) -> None:
    app.state.bundle = load_model(cfg.model_path) if cfg.model_path.exists() else None
    app.state.metrics_meta = _load_json_if_exists(cfg.metrics_path)
    app.state.gate_meta = _load_json_if_exists(cfg.promotion_gate_path)
    app.state.drift = DriftMonitor(_load_json_if_exists(cfg.drift_reference_path))


def create_app(cfg: Optional[Config] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = cfg or Config()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _load_runtime_artifacts(application, cfg)
        yield

    application = FastAPI(
        title="Mobile Price Classification Service",
        description="Production ML service classifying mobile phones into 4 price tiers (0-3).",
        version=os.getenv("APP_VERSION", "1.0.0"),
        lifespan=lifespan,
    )
    application.state.cfg = cfg
    application.state.bundle = None
    application.state.metrics_meta = None
    application.state.gate_meta = None
    application.state.drift = DriftMonitor(None)
    application.state.telemetry = _ServiceMetrics()

    @application.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Only the inference routes: probes and scrapes would hide real traffic and slow requests.
            path = request.url.path
            if path in ("/predict", "/predict/batch"):
                telemetry = application.state.telemetry
                telemetry.requests.labels(path, str(status)).inc()
                telemetry.latency.labels(path).observe(time.perf_counter() - start)

    def _require_bundle() -> dict:
        if application.state.bundle is None:
            _load_runtime_artifacts(application, cfg)
        if application.state.bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact not loaded. Run training before serving predictions.",
            )
        return application.state.bundle

    @application.get("/", tags=["service"])
    def root() -> dict:
        return {
            "service": "mobile-price-classifier",
            "version": application.version,
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
        }

    @application.get("/health", tags=["probes"])
    def health() -> dict:
        return {"status": "ok"}

    @application.get("/ready", tags=["probes"])
    def ready() -> dict:
        if application.state.bundle is None:
            _load_runtime_artifacts(application, cfg)
        if application.state.bundle is None:
            raise HTTPException(status_code=503, detail="Model artifact unavailable")
        meta = application.state.metrics_meta or {}
        return {
            "status": "ready",
            "model_loaded": True,
            "best_model": meta.get("best_model"),
            "val_accuracy": meta.get("val_accuracy"),
        }

    @application.get("/model-info", tags=["service"])
    def model_info() -> dict:
        bundle = _require_bundle()
        meta = application.state.metrics_meta or {}
        gate = application.state.gate_meta or {}
        return {
            "version": application.version,
            "best_model": meta.get("best_model"),
            "best_params": meta.get("best_params"),
            "val_accuracy": meta.get("val_accuracy"),
            "val_macro_f1": meta.get("val_macro_f1"),
            "features": bundle["features"],
            "label_names": {str(k): v for k, v in bundle["label_names"].items()},
            "promotion_gate": {
                "status": gate.get("status"),
                "passed": gate.get("passed"),
            },
        }

    @application.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(payload: PhoneFeatures, x_imputed_features: str = Header(default="")) -> PredictionResponse:
        """X-Imputed-Features lists specs the caller guessed, so drift monitoring can ignore them."""
        bundle = _require_bundle()
        start = time.perf_counter()
        features = payload.model_dump()
        result = predict_one(features, bundle)
        elapsed = time.perf_counter() - start
        label = str(result["label"])
        application.state.telemetry.record_labels([label])
        application.state.drift.observe(features, x_imputed_features.split(","))
        return PredictionResponse(
            prediction=int(result["prediction"]),
            label=label,
            probabilities=_extract_probabilities(result, bundle["label_names"]),
            latency_ms=round(elapsed * 1000.0, 3),
        )

    @application.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        bundle = _require_bundle()
        start = time.perf_counter()
        df = pd.DataFrame([item.model_dump() for item in payload.items])
        df_out = predict_dataframe(df, bundle)
        elapsed = time.perf_counter() - start
        per_item_ms = round((elapsed * 1000.0) / len(df_out), 3)

        predictions = []
        labels = []
        for row in df_out.to_dict(orient="records"):
            label = str(row["label"])
            labels.append(label)
            predictions.append(
                PredictionResponse(
                    prediction=int(row["prediction"]),
                    label=label,
                    probabilities=_extract_probabilities(row, bundle["label_names"]),
                    latency_ms=per_item_ms,
                )
            )
        application.state.telemetry.record_labels(labels)
        for item in payload.items:
            application.state.drift.observe(item.model_dump())
        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            latency_ms=round(elapsed * 1000.0, 3),
        )

    @application.get("/metrics", tags=["observability"])
    def metrics() -> Response:
        return Response(
            content=application.state.telemetry.to_prometheus(application.state.drift.scores()),
            media_type=CONTENT_TYPE_LATEST,
        )

    return application


app = create_app()
