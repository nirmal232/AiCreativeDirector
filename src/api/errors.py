"""Error response models and FastAPI exception handlers.

Provides a consistent error response structure across the API with an ErrorCode
enum, a SystemError Pydantic model, and exception handlers for validation errors,
HTTP exceptions, and unexpected exceptions.

Validates: Requirements 1.5, 2.6
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ErrorCode enum
# ---------------------------------------------------------------------------


class ErrorCode(str, Enum):
    """Standardised error codes returned by the API."""

    VALIDATION_ERROR = "VALIDATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    GENERATION_FAILED = "GENERATION_FAILED"
    INVALID_PRODUCT_IMAGE = "INVALID_PRODUCT_IMAGE"
    INSUFFICIENT_IMAGE_QUALITY = "INSUFFICIENT_IMAGE_QUALITY"
    LLM_ERROR = "LLM_ERROR"
    VISION_MODEL_ERROR = "VISION_MODEL_ERROR"
    GENERATION_API_ERROR = "GENERATION_API_ERROR"
    GENERATION_RETRY_EXHAUSTED = "GENERATION_RETRY_EXHAUSTED"
    MCP_CONNECTION_FAILED = "MCP_CONNECTION_FAILED"
    MCP_CACHE_MISS = "MCP_CACHE_MISS"
    EVALUATION_FAILED = "EVALUATION_FAILED"
    DATABASE_ERROR = "DATABASE_ERROR"
    DATABASE_CONNECTION_FAILED = "DATABASE_CONNECTION_FAILED"
    STORAGE_ERROR = "STORAGE_ERROR"
    WORKFLOW_PARTIAL_FAILURE = "WORKFLOW_PARTIAL_FAILURE"
    CHECKPOINT_ERROR = "CHECKPOINT_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


# ---------------------------------------------------------------------------
# SystemError response model
# ---------------------------------------------------------------------------


class SystemError(BaseModel):
    """Consistent error response body returned by all exception handlers."""

    error_code: ErrorCode = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error message")
    details: Dict[str, Any] = Field(
        default_factory=dict, description="Additional error context"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of the error",
    )


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Handle Pydantic / FastAPI request validation errors (422)."""
    error = SystemError(
        error_code=ErrorCode.VALIDATION_ERROR,
        message="Request validation failed",
        details={"errors": exc.errors()},
    )
    return JSONResponse(status_code=422, content=error.model_dump(mode="json"))


async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    """Handle explicit HTTPException instances with a consistent format."""
    # Map well-known status codes to specific error codes
    code_map: Dict[int, ErrorCode] = {
        404: ErrorCode.NOT_FOUND,
    }
    error_code = code_map.get(exc.status_code, ErrorCode.INTERNAL_ERROR)
    if exc.status_code < 500:
        error_code = code_map.get(exc.status_code, ErrorCode.VALIDATION_ERROR)

    error = SystemError(
        error_code=error_code,
        message=str(exc.detail) if exc.detail else "HTTP error",
        details={"status_code": exc.status_code},
    )
    return JSONResponse(status_code=exc.status_code, content=error.model_dump(mode="json"))


async def general_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler for unexpected exceptions (500)."""
    logger.exception("Unhandled exception: %s", exc)
    error = SystemError(
        error_code=ErrorCode.INTERNAL_ERROR,
        message="An unexpected error occurred",
    )
    return JSONResponse(status_code=500, content=error.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Registration helper
# ---------------------------------------------------------------------------


def register_exception_handlers(app: FastAPI) -> None:
    """Register all custom exception handlers on the given FastAPI app."""
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)
