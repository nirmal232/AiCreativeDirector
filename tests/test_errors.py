"""Tests for error response models and exception handlers.

Covers task 18.1:
- ErrorCode enum values
- SystemError Pydantic model
- FastAPI exception handlers for RequestValidationError, HTTPException, and
  general exceptions
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api.errors import (
    ErrorCode,
    SystemError,
    register_exception_handlers,
)


# ---------------------------------------------------------------------------
# ErrorCode enum tests
# ---------------------------------------------------------------------------


class TestErrorCode:
    def test_validation_error_exists(self):
        assert ErrorCode.VALIDATION_ERROR == "VALIDATION_ERROR"

    def test_not_found_exists(self):
        assert ErrorCode.NOT_FOUND == "NOT_FOUND"

    def test_internal_error_exists(self):
        assert ErrorCode.INTERNAL_ERROR == "INTERNAL_ERROR"

    def test_generation_failed_exists(self):
        assert ErrorCode.GENERATION_FAILED == "GENERATION_FAILED"

    def test_all_codes_are_strings(self):
        for code in ErrorCode:
            assert isinstance(code.value, str)

    def test_expected_codes_present(self):
        expected = {
            "VALIDATION_ERROR",
            "NOT_FOUND",
            "INTERNAL_ERROR",
            "GENERATION_FAILED",
            "GENERATION_API_ERROR",
            "GENERATION_RETRY_EXHAUSTED",
            "MCP_CONNECTION_FAILED",
            "UNKNOWN_ERROR",
        }
        actual = {c.value for c in ErrorCode}
        assert expected.issubset(actual)


# ---------------------------------------------------------------------------
# SystemError model tests
# ---------------------------------------------------------------------------


class TestSystemError:
    def test_minimal_construction(self):
        err = SystemError(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="something broke",
        )
        assert err.error_code == ErrorCode.INTERNAL_ERROR
        assert err.message == "something broke"
        assert err.details == {}
        assert isinstance(err.timestamp, datetime)

    def test_with_details(self):
        err = SystemError(
            error_code=ErrorCode.VALIDATION_ERROR,
            message="bad input",
            details={"field": "name"},
        )
        assert err.details == {"field": "name"}

    def test_timestamp_is_utc(self):
        err = SystemError(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="test",
        )
        assert err.timestamp.tzinfo is not None

    def test_json_serialisation_roundtrip(self):
        err = SystemError(
            error_code=ErrorCode.NOT_FOUND,
            message="not found",
            details={"id": "abc"},
        )
        data = err.model_dump(mode="json")
        assert data["error_code"] == "NOT_FOUND"
        assert data["message"] == "not found"
        assert "timestamp" in data


# ---------------------------------------------------------------------------
# Exception handler integration tests
# ---------------------------------------------------------------------------


def _create_error_test_app() -> FastAPI:
    """Build a minimal FastAPI app with exception handlers registered."""

    @asynccontextmanager
    async def _noop_lifespan(app: FastAPI):
        yield

    test_app = FastAPI(lifespan=_noop_lifespan)

    # A route that raises HTTPException 404
    @test_app.get("/raise-404")
    async def raise_404():
        raise HTTPException(status_code=404, detail="Resource not found")

    # A route that raises HTTPException 400
    @test_app.get("/raise-400")
    async def raise_400():
        raise HTTPException(status_code=400, detail="Bad request")

    # A route that raises HTTPException 500
    @test_app.get("/raise-500")
    async def raise_500():
        raise HTTPException(status_code=500, detail="Server error")

    # A route that raises an unexpected exception
    @test_app.get("/raise-unexpected")
    async def raise_unexpected():
        raise RuntimeError("kaboom")

    # A route with a Pydantic body for validation errors
    from pydantic import BaseModel, Field

    class StrictBody(BaseModel):
        value: int = Field(..., gt=0)

    @test_app.post("/validate")
    async def validate_body(body: StrictBody):
        return {"ok": True}

    register_exception_handlers(test_app)
    return test_app


@pytest.fixture
def error_client():
    app = _create_error_test_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


class TestValidationExceptionHandler:
    def test_returns_422(self, error_client):
        resp = error_client.post("/validate", json={"value": -1})
        assert resp.status_code == 422

    def test_body_has_error_code(self, error_client):
        resp = error_client.post("/validate", json={"value": -1})
        body = resp.json()
        assert body["error_code"] == "VALIDATION_ERROR"

    def test_body_has_message(self, error_client):
        resp = error_client.post("/validate", json={"value": -1})
        body = resp.json()
        assert body["message"] == "Request validation failed"

    def test_body_has_details_with_errors(self, error_client):
        resp = error_client.post("/validate", json={"value": -1})
        body = resp.json()
        assert "errors" in body["details"]
        assert len(body["details"]["errors"]) > 0

    def test_body_has_timestamp(self, error_client):
        resp = error_client.post("/validate", json={"value": -1})
        body = resp.json()
        assert "timestamp" in body


class TestHTTPExceptionHandler:
    def test_404_status_code(self, error_client):
        resp = error_client.get("/raise-404")
        assert resp.status_code == 404

    def test_404_error_code(self, error_client):
        resp = error_client.get("/raise-404")
        body = resp.json()
        assert body["error_code"] == "NOT_FOUND"

    def test_404_message(self, error_client):
        resp = error_client.get("/raise-404")
        body = resp.json()
        assert body["message"] == "Resource not found"

    def test_400_status_code(self, error_client):
        resp = error_client.get("/raise-400")
        assert resp.status_code == 400

    def test_400_error_code_is_validation(self, error_client):
        resp = error_client.get("/raise-400")
        body = resp.json()
        # Client errors (< 500) that aren't 404 map to VALIDATION_ERROR
        assert body["error_code"] == "VALIDATION_ERROR"

    def test_500_error_code_is_internal(self, error_client):
        resp = error_client.get("/raise-500")
        body = resp.json()
        assert body["error_code"] == "INTERNAL_ERROR"

    def test_body_has_timestamp(self, error_client):
        resp = error_client.get("/raise-404")
        body = resp.json()
        assert "timestamp" in body


class TestGeneralExceptionHandler:
    def test_returns_500(self, error_client):
        resp = error_client.get("/raise-unexpected")
        assert resp.status_code == 500

    def test_error_code_is_internal(self, error_client):
        resp = error_client.get("/raise-unexpected")
        body = resp.json()
        assert body["error_code"] == "INTERNAL_ERROR"

    def test_message_is_generic(self, error_client):
        resp = error_client.get("/raise-unexpected")
        body = resp.json()
        assert body["message"] == "An unexpected error occurred"

    def test_details_empty_by_default(self, error_client):
        resp = error_client.get("/raise-unexpected")
        body = resp.json()
        assert body["details"] == {}

    def test_body_has_timestamp(self, error_client):
        resp = error_client.get("/raise-unexpected")
        body = resp.json()
        assert "timestamp" in body


class TestRegisterExceptionHandlers:
    def test_registers_on_fresh_app(self):
        app = FastAPI()
        register_exception_handlers(app)
        # exception_handlers is a dict keyed by exception class
        handler_keys = set(app.exception_handlers.keys())
        from fastapi.exceptions import RequestValidationError

        assert RequestValidationError in handler_keys
        assert HTTPException in handler_keys
        assert Exception in handler_keys
