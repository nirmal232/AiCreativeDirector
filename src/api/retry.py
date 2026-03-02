"""General-purpose retry wrapper for external API calls.

Provides a configurable ``call_with_retry`` function built on *tenacity*
that can be used for any async external call (LLM, MCP, image generation,
etc.).  The wrapper uses exponential backoff and re-raises failures with
appropriate error context.

Validates: Requirements 2.5
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Tuple, Type

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Default exception types that trigger a retry
DEFAULT_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    httpx.HTTPError,
    TimeoutError,
    ConnectionError,
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(DEFAULT_RETRYABLE_EXCEPTIONS),
    reraise=True,
)
async def call_with_retry(func: Callable[..., Any], **kwargs: Any) -> Any:
    """Generic retry wrapper with exponential backoff for external API calls.

    Calls *func* with the supplied keyword arguments and retries up to
    3 times on retryable exceptions (HTTP errors, timeouts, connection
    errors) using exponential backoff (1 s → 2 s → …, capped at 10 s).

    After all retry attempts are exhausted the original exception is
    re-raised so callers can handle it appropriately.

    Parameters
    ----------
    func:
        An async callable to invoke.  This can be any coroutine function
        such as an ``httpx`` request, an LLM call, or an MCP connector
        method.
    **kwargs:
        Keyword arguments forwarded to *func*.

    Returns
    -------
    Any
        The return value of *func*.

    Raises
    ------
    Exception
        The last exception raised by *func* after retries are exhausted.
    """
    return await func(**kwargs)
