"""
Application middleware helpers.
"""

import os
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.rate_limit import limiter
from core.logging import request_id_var


def configure_middleware(app: FastAPI) -> None:
    """Configure CORS and global error handling."""
    origins = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ALLOWED_ORIGINS",
            "http://localhost:8000,http://127.0.0.1:8000",
        ).split(",")
        if origin.strip()
    ]
    allow_all_origins = origins == ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request_id_var.set(request_id)
        started = time.perf_counter()
        if not request.url.path.startswith("/api/"):
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        client = request.client.host if request.client else "unknown"
        decision = limiter.hit(client)
        if not decision.allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again shortly."},
                headers={"Retry-After": str(max(1, round(decision.retry_after_seconds))), "X-Request-ID": request_id},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, decision.limit - decision.count))
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        logging.getLogger("api").info(
            "request_complete",
            extra={"stage": request.url.path, "latency_ms": round((time.perf_counter() - started) * 1000, 2)},
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        debug = os.getenv("APP_DEBUG", "false").lower() == "true"
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "path": str(request.url.path),
                "request_id": request_id,
                "error": str(exc) if debug else "hidden",
            },
            headers={"X-Request-ID": request_id},
        )
