from __future__ import annotations

import time
import uuid
from typing import List

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from inference.schemas import PredictRequest, PredictResponse
from inference.router import router


# ============================================================
# Application Setup
# ============================================================

APP_NAME = "nlp-intelligence-api"
APP_VERSION = "v1"

app = FastAPI(
    title="NLP Intelligence Platform",
    description="Production-grade NLP inference service",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ------------------------------------------------------------
# Middleware
# ------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Request Lifecycle Hooks
# ============================================================

@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """
    Attach request metadata for tracing and latency measurement.
    """
    request_id = request.headers.get(
        "X-Request-ID", str(uuid.uuid4())
    )
    start_time = time.perf_counter()

    response = await call_next(request)

    latency_ms = (time.perf_counter() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Latency-ms"] = f"{latency_ms:.2f}"

    return response


# ============================================================
# Exception Handling
# ============================================================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catch-all exception handler to prevent leaking internals.
    """
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "Unexpected server error",
                "request_id": request.headers.get("X-Request-ID"),
            }
        },
    )


# ============================================================
# Health & Readiness
# ============================================================

@app.get("/health", tags=["health"])
async def health_check():
    """
    Lightweight health check for:
    - Kubernetes probes
    - Load balancers
    """
    return {
        "status": "ok",
        "service": APP_NAME,
        "version": APP_VERSION,
    }


# ============================================================
# Routers
# ============================================================

app.include_router(
    router,
    prefix="/api/v1",
    tags=["inference"],
)
