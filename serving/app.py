"""FastAPI service: `/health` and `/predict`, with schema validation and graceful degradation.

Run it with `uv run uvicorn serving.app:app`. Artifacts are read from `artifacts/` (override with `ARTIFACT_DIR`).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import PredictionResponse, TransactionRequest
from serving.scoring import Scorer

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def create_app(scorer: Scorer | None = None) -> FastAPI:
    """Build the service around a scorer; tests pass their own, the module-level `app` uses the real artifacts."""
    scorer = scorer or Scorer(os.environ.get("ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))
    app = FastAPI(title="Fraud detection service", version="1.0.0")

    @app.middleware("http")
    async def add_processing_time(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
        return response

    @app.exception_handler(RequestValidationError)
    async def reject_invalid_payload(request: Request, error: RequestValidationError):
        # The default handler echoes the rejected input; a NaN or Infinity literal there cannot be written as JSON and
        # turned the 422 into a 500. Field location, type and message are enough for the caller to fix the request.
        errors = [{key: item[key] for key in ("type", "loc", "msg") if key in item} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health")
    def health():
        if not scorer.available():
            return JSONResponse(status_code=503, content={"status": "degraded", "detail": "model artifacts not found"})
        return {"status": "ok", "model": scorer.model_name, "threshold": scorer.threshold}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: TransactionRequest):
        # The cause is logged by the scorer; the response names no local paths.
        if not scorer.available():
            raise HTTPException(status_code=503, detail="model artifacts unavailable")
        return scorer.score_one(request.model_dump())

    return app


app = create_app()
