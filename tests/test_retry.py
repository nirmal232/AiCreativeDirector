"""Tests for the general-purpose call_with_retry wrapper.

Validates: Requirements 2.5
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
from tenacity import wait_none

from src.api.retry import call_with_retry


class TestCallWithRetry:
    """Tests for call_with_retry (Requirement 2.5)."""

    @pytest.fixture(autouse=True)
    def _no_wait(self):
        """Remove real wait times from the retry decorator for fast tests."""
        original_wait = call_with_retry.retry.wait
        call_with_retry.retry.wait = wait_none()
        yield
        call_with_retry.retry.wait = original_wait

    # -- success paths -------------------------------------------------------

    async def test_returns_result_on_first_success(self):
        """When the callable succeeds immediately, return its result."""
        func = AsyncMock(return_value={"status": "ok"})

        result = await call_with_retry(func, key="value")

        assert result == {"status": "ok"}
        func.assert_called_once_with(key="value")

    async def test_forwards_kwargs(self):
        """All keyword arguments are forwarded to the wrapped function."""
        func = AsyncMock(return_value="done")

        await call_with_retry(func, a=1, b="two", c=[3])

        func.assert_called_once_with(a=1, b="two", c=[3])

    # -- retry on transient errors -------------------------------------------

    async def test_retries_on_timeout_then_succeeds(self):
        """TimeoutError triggers a retry; success on second attempt."""
        func = AsyncMock(side_effect=[TimeoutError("timed out"), "ok"])

        result = await call_with_retry(func)

        assert result == "ok"
        assert func.call_count == 2

    async def test_retries_on_http_error_then_succeeds(self):
        """httpx.HTTPError triggers a retry; success on second attempt."""
        func = AsyncMock(
            side_effect=[httpx.HTTPError("server error"), {"data": "img"}]
        )

        result = await call_with_retry(func)

        assert result == {"data": "img"}
        assert func.call_count == 2

    async def test_retries_on_connection_error_then_succeeds(self):
        """ConnectionError triggers a retry; success on second attempt."""
        func = AsyncMock(side_effect=[ConnectionError("refused"), 42])

        result = await call_with_retry(func)

        assert result == 42
        assert func.call_count == 2

    async def test_retries_twice_then_succeeds(self):
        """Two failures followed by success on the third attempt."""
        func = AsyncMock(
            side_effect=[
                TimeoutError("t1"),
                ConnectionError("c1"),
                "success",
            ]
        )

        result = await call_with_retry(func)

        assert result == "success"
        assert func.call_count == 3

    # -- exhaustion ----------------------------------------------------------

    async def test_raises_after_three_failures(self):
        """After 3 consecutive retryable failures the exception is re-raised."""
        func = AsyncMock(side_effect=TimeoutError("permanent"))

        with pytest.raises(TimeoutError, match="permanent"):
            await call_with_retry(func)

        assert func.call_count == 3

    async def test_raises_http_error_after_exhaustion(self):
        """httpx.HTTPError is re-raised after retries are exhausted."""
        func = AsyncMock(side_effect=httpx.HTTPError("bad gateway"))

        with pytest.raises(httpx.HTTPError, match="bad gateway"):
            await call_with_retry(func)

        assert func.call_count == 3

    # -- non-retryable errors ------------------------------------------------

    async def test_non_retryable_error_raises_immediately(self):
        """Errors not in the retryable set are raised without retry."""
        func = AsyncMock(side_effect=ValueError("bad input"))

        with pytest.raises(ValueError, match="bad input"):
            await call_with_retry(func)

        assert func.call_count == 1
