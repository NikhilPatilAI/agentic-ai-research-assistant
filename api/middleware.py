"""
Application middleware helpers.
"""

import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


_rate_buckets: dict[str, list[float]] = {}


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
        if not request.url.path.startswith("/api/"):
            return await call_next(request)

        limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
        now = time.time()
        client = request.client.host if request.client else "unknown"
        bucket = [ts for ts in _rate_buckets.get(client, []) if now - ts < 60]

        if len(bucket) >= limit:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again shortly."},
            )

        bucket.append(now)
        _rate_buckets[client] = bucket
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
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
