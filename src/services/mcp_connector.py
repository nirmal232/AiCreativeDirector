"""MCP (Model Context Protocol) connector for retrieving brand assets and guidelines.

This module provides the MCPConnector class that communicates with an MCP server
to fetch brand assets (logos, color palettes, fonts, reference images) and brand
guidelines for use by the Composition Analyst and Brand Evaluator agents.

Includes a PostgreSQL cache layer using the BrandAssetCache model to reduce
MCP API calls and provide fallback when the server is unavailable.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings, get_settings
from src.models.brand_cache import BrandAssetCache

logger = logging.getLogger(__name__)


class MCPConnectorError(Exception):
    """Raised when the MCP server is unavailable or returns an error."""


class MCPConnector:
    """Connector for retrieving brand data from an MCP server.

    Supports an optional SQLAlchemy AsyncSession for PostgreSQL-backed caching
    of brand assets and guidelines. When a session is provided, results are
    cached with a configurable TTL and served from cache on subsequent requests.
    """

    def __init__(
        self,
        server_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_ms: Optional[int] = None,
        db: Optional[AsyncSession] = None,
        cache_ttl_seconds: Optional[int] = None,
    ) -> None:
        self.db = db

        if server_url is not None and timeout_ms is not None:
            # All connection params provided explicitly – skip settings lookup.
            self.server_url = server_url.rstrip("/")
            self.api_key = api_key
            self.timeout_seconds = timeout_ms / 1000
            self.cache_ttl_seconds = cache_ttl_seconds if cache_ttl_seconds is not None else 3600
        else:
            settings = get_settings()
            self.server_url = (server_url or settings.mcp_server_url).rstrip("/")
            self.api_key = api_key if api_key is not None else settings.mcp_api_key
            self.timeout_seconds = (timeout_ms or settings.mcp_connection_timeout_ms) / 1000
            self.cache_ttl_seconds = (
                cache_ttl_seconds
                if cache_ttl_seconds is not None
                else settings.mcp_cache_ttl_seconds
            )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    async def get_brand_assets(self, brand_id: str) -> dict:
        """Retrieve brand assets (logos, colors, fonts, images) for a brand.

        Checks the PostgreSQL cache first (if a db session is available).
        On cache miss, fetches from the MCP server and caches the result.
        If the MCP server is unavailable, falls back to expired cached data.

        Args:
            brand_id: The unique identifier of the brand.

        Returns:
            A dict containing the brand asset data.

        Raises:
            MCPConnectorError: If the MCP server is unreachable or returns an
                error and no cached data is available.
        """
        if self.db is not None:
            cached = await self._get_from_cache(brand_id, "assets")
            if cached is not None:
                return cached

        try:
            assets = await self._fetch_from_mcp(f"/brands/{brand_id}/assets")
        except MCPConnectorError:
            # Fallback to expired cache if available
            if self.db is not None:
                fallback = await self._get_from_cache(brand_id, "assets", ignore_expiry=True)
                if fallback is not None:
                    logger.warning(
                        "MCP server unavailable, using cached brand assets for %s",
                        brand_id,
                    )
                    return fallback
            raise MCPConnectorError(
                f"MCP server unavailable and no cached brand assets for {brand_id}"
            )

        if self.db is not None:
            await self._set_cache(brand_id, "assets", assets)

        return assets

    async def get_brand_guidelines(self, brand_id: str) -> dict:
        """Retrieve brand guidelines for a brand.

        Checks the PostgreSQL cache first (if a db session is available).
        On cache miss, fetches from the MCP server and caches the result.
        If the MCP server is unavailable, falls back to expired cached data.

        Args:
            brand_id: The unique identifier of the brand.

        Returns:
            A dict containing the brand guideline data.

        Raises:
            MCPConnectorError: If the MCP server is unreachable or returns an
                error and no cached data is available.
        """
        if self.db is not None:
            cached = await self._get_from_cache(brand_id, "guidelines")
            if cached is not None:
                return cached

        try:
            guidelines = await self._fetch_from_mcp(f"/brands/{brand_id}/guidelines")
        except MCPConnectorError:
            # Fallback to expired cache if available
            if self.db is not None:
                fallback = await self._get_from_cache(brand_id, "guidelines", ignore_expiry=True)
                if fallback is not None:
                    logger.warning(
                        "MCP server unavailable, using cached brand guidelines for %s",
                        brand_id,
                    )
                    return fallback
            raise MCPConnectorError(
                f"MCP server unavailable and no cached brand guidelines for {brand_id}"
            )

        if self.db is not None:
            await self._set_cache(brand_id, "guidelines", guidelines)

        return guidelines

    async def clear_cache(self, brand_id: Optional[str] = None) -> None:
        """Clear cache entries from the database.

        Args:
            brand_id: If provided, only clear cache for this brand.
                      If ``None``, clear all cache entries.

        Raises:
            RuntimeError: If no database session is available.
        """
        if self.db is None:
            raise RuntimeError("Cannot clear cache without a database session")

        if brand_id is not None:
            stmt = delete(BrandAssetCache).where(BrandAssetCache.brand_id == brand_id)
        else:
            stmt = delete(BrandAssetCache)

        await self.db.execute(stmt)
        await self.db.commit()

    # -----------------------------------------------------------------
    # Cache helpers
    # -----------------------------------------------------------------

    async def _get_from_cache(
        self,
        brand_id: str,
        cache_type: str,
        ignore_expiry: bool = False,
    ) -> Optional[dict]:
        """Look up cached data in the BrandAssetCache table.

        Args:
            brand_id: Brand identifier.
            cache_type: ``"assets"`` or ``"guidelines"``.
            ignore_expiry: When ``True``, return data even if expired.

        Returns:
            The cached dict or ``None`` if no valid entry exists.
        """
        if self.db is None:
            return None

        stmt = select(BrandAssetCache).where(
            BrandAssetCache.brand_id == brand_id,
            BrandAssetCache.cache_type == cache_type,
        )
        if not ignore_expiry:
            stmt = stmt.where(BrandAssetCache.expires_at > datetime.now(timezone.utc))

        result = await self.db.execute(stmt)
        row = result.scalar_one_or_none()
        return row.data if row else None

    async def _set_cache(
        self,
        brand_id: str,
        cache_type: str,
        data: dict,
    ) -> None:
        """Store data in the BrandAssetCache table (upsert).

        Args:
            brand_id: Brand identifier.
            cache_type: ``"assets"`` or ``"guidelines"``.
            data: The JSON-serialisable dict to cache.
        """
        if self.db is None:
            return

        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=self.cache_ttl_seconds)

        stmt = insert(BrandAssetCache).values(
            brand_id=brand_id,
            cache_type=cache_type,
            data=data,
            cached_at=now,
            expires_at=expires_at,
        ).on_conflict_do_update(
            index_elements=["brand_id", "cache_type"],
            set_={
                "data": data,
                "cached_at": now,
                "expires_at": expires_at,
            },
        )
        await self.db.execute(stmt)
        await self.db.commit()

    # -----------------------------------------------------------------
    # MCP HTTP transport
    # -----------------------------------------------------------------

    async def _fetch_from_mcp(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Send an HTTP GET request to the MCP server.

        Args:
            endpoint: The API endpoint path (e.g. ``/brands/{id}/assets``).
            params: Optional query parameters for the request.

        Returns:
            Parsed JSON response as a dict.

        Raises:
            MCPConnectorError: On network errors or non-2xx responses.
        """
        url = f"{self.server_url}{endpoint}"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url, headers=headers, params=params)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "MCP server returned %s for %s: %s",
                exc.response.status_code,
                url,
                exc.response.text,
            )
            raise MCPConnectorError(
                f"MCP server error {exc.response.status_code} for {endpoint}"
            ) from exc
        except httpx.RequestError as exc:
            logger.error("MCP server unreachable at %s: %s", url, exc)
            raise MCPConnectorError(
                f"MCP server unreachable: {exc}"
            ) from exc
