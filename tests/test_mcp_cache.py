"""Tests for MCPConnector PostgreSQL cache layer."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest

from src.models.brand_cache import BrandAssetCache
from src.services.mcp_connector import MCPConnector, MCPConnectorError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_SERVER = "http://mcp.test:9000"
BRAND_ID = str(uuid4())


def _make_mock_session():
    """Create a mock AsyncSession with common async methods."""
    session = AsyncMock()
    session.add = MagicMock()
    return session


def _make_connector(db=None, cache_ttl_seconds=3600, **kwargs) -> MCPConnector:
    """Create a connector with explicit params (no env lookup)."""
    return MCPConnector(
        server_url=kwargs.get("server_url", FAKE_SERVER),
        api_key=kwargs.get("api_key"),
        timeout_ms=kwargs.get("timeout_ms", 3000),
        db=db,
        cache_ttl_seconds=cache_ttl_seconds,
    )


def _make_cache_row(data: dict, expired: bool = False) -> MagicMock:
    """Create a mock BrandAssetCache row."""
    row = MagicMock(spec=BrandAssetCache)
    row.data = data
    if expired:
        row.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
    else:
        row.expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
    return row


# ---------------------------------------------------------------------------
# Constructor – db and cache_ttl_seconds
# ---------------------------------------------------------------------------


class TestMCPConnectorCacheInit:
    def test_accepts_db_session(self):
        db = _make_mock_session()
        c = _make_connector(db=db)
        assert c.db is db

    def test_db_defaults_to_none(self):
        c = _make_connector()
        assert c.db is None

    def test_custom_cache_ttl(self):
        c = _make_connector(cache_ttl_seconds=120)
        assert c.cache_ttl_seconds == 120

    def test_default_cache_ttl(self):
        c = _make_connector()
        assert c.cache_ttl_seconds == 3600

    def test_cache_ttl_from_settings(self, monkeypatch):
        monkeypatch.setenv("HF_API_TOKEN", "k")
        monkeypatch.setenv("MCP_SERVER_URL", "http://from-env:8080")
        monkeypatch.setenv("MCP_CACHE_TTL_SECONDS", "7200")
        import src.config
        src.config._settings = None
        try:
            c = MCPConnector()
            assert c.cache_ttl_seconds == 7200
        finally:
            src.config._settings = None


# ---------------------------------------------------------------------------
# _get_from_cache
# ---------------------------------------------------------------------------


class TestGetFromCache:
    async def test_returns_cached_data(self):
        db = _make_mock_session()
        cached_data = {"logos": [{"id": "l1"}], "colors": ["#fff"]}
        row = _make_cache_row(data=cached_data)

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = row
        db.execute.return_value = mock_result

        c = _make_connector(db=db)
        result = await c._get_from_cache(BRAND_ID, "assets")

        assert result == cached_data
        db.execute.assert_awaited_once()

    async def test_returns_none_when_no_cache_entry(self):
        db = _make_mock_session()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        db.execute.return_value = mock_result

        c = _make_connector(db=db)
        result = await c._get_from_cache(BRAND_ID, "assets")

        assert result is None

    async def test_returns_none_when_no_db_session(self):
        c = _make_connector(db=None)
        result = await c._get_from_cache(BRAND_ID, "assets")
        assert result is None

    async def test_ignore_expiry_returns_expired_data(self):
        db = _make_mock_session()
        cached_data = {"old": True}
        row = _make_cache_row(data=cached_data, expired=True)

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = row
        db.execute.return_value = mock_result

        c = _make_connector(db=db)
        result = await c._get_from_cache(BRAND_ID, "assets", ignore_expiry=True)

        assert result == cached_data


# ---------------------------------------------------------------------------
# _set_cache
# ---------------------------------------------------------------------------


class TestSetCache:
    async def test_executes_upsert_and_commits(self):
        db = _make_mock_session()
        c = _make_connector(db=db)

        await c._set_cache(BRAND_ID, "assets", {"logos": []})

        db.execute.assert_awaited_once()
        db.commit.assert_awaited_once()

    async def test_no_op_when_no_db_session(self):
        c = _make_connector(db=None)
        # Should not raise
        await c._set_cache(BRAND_ID, "assets", {"logos": []})

    async def test_uses_configured_ttl(self):
        db = _make_mock_session()
        c = _make_connector(db=db, cache_ttl_seconds=600)

        await c._set_cache(BRAND_ID, "guidelines", {"rules": []})

        # Verify execute was called (the TTL is embedded in the SQL statement)
        db.execute.assert_awaited_once()
        db.commit.assert_awaited_once()


# ---------------------------------------------------------------------------
# clear_cache
# ---------------------------------------------------------------------------


class TestClearCache:
    async def test_clear_all_cache(self):
        db = _make_mock_session()
        c = _make_connector(db=db)

        await c.clear_cache()

        db.execute.assert_awaited_once()
        db.commit.assert_awaited_once()

    async def test_clear_cache_for_specific_brand(self):
        db = _make_mock_session()
        c = _make_connector(db=db)

        await c.clear_cache(brand_id=BRAND_ID)

        db.execute.assert_awaited_once()
        db.commit.assert_awaited_once()

    async def test_clear_cache_raises_without_db(self):
        c = _make_connector(db=None)

        with pytest.raises(RuntimeError, match="Cannot clear cache without a database session"):
            await c.clear_cache()


# ---------------------------------------------------------------------------
# get_brand_assets – cache integration
# ---------------------------------------------------------------------------


class TestGetBrandAssetsWithCache:
    async def test_returns_cached_assets_without_mcp_call(self):
        db = _make_mock_session()
        cached_data = {"brand_id": BRAND_ID, "logos": []}

        row = _make_cache_row(data=cached_data)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = row
        db.execute.return_value = mock_result

        c = _make_connector(db=db)
        result = await c.get_brand_assets(BRAND_ID)

        assert result == cached_data
        # Only the cache SELECT should have been called, no HTTP request
        db.execute.assert_awaited_once()

    async def test_fetches_from_mcp_on_cache_miss_and_caches(self, httpx_mock):
        db = _make_mock_session()
        mcp_data = {"brand_id": BRAND_ID, "logos": [{"id": "l1"}]}

        # Cache miss
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        db.execute.return_value = mock_result

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            json=mcp_data,
        )

        c = _make_connector(db=db)
        result = await c.get_brand_assets(BRAND_ID)

        assert result == mcp_data
        # Two db calls: one for cache lookup, one for cache set
        assert db.execute.await_count == 2
        db.commit.assert_awaited_once()

    async def test_works_without_db_session(self, httpx_mock):
        mcp_data = {"brand_id": BRAND_ID, "logos": []}

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            json=mcp_data,
        )

        c = _make_connector(db=None)
        result = await c.get_brand_assets(BRAND_ID)

        assert result == mcp_data


# ---------------------------------------------------------------------------
# get_brand_guidelines – cache integration
# ---------------------------------------------------------------------------


class TestGetBrandGuidelinesWithCache:
    async def test_returns_cached_guidelines_without_mcp_call(self):
        db = _make_mock_session()
        cached_data = {"brand_id": BRAND_ID, "visual_styles": []}

        row = _make_cache_row(data=cached_data)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = row
        db.execute.return_value = mock_result

        c = _make_connector(db=db)
        result = await c.get_brand_guidelines(BRAND_ID)

        assert result == cached_data
        db.execute.assert_awaited_once()

    async def test_fetches_from_mcp_on_cache_miss_and_caches(self, httpx_mock):
        db = _make_mock_session()
        mcp_data = {"brand_id": BRAND_ID, "visual_styles": [{"name": "modern"}]}

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        db.execute.return_value = mock_result

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            json=mcp_data,
        )

        c = _make_connector(db=db)
        result = await c.get_brand_guidelines(BRAND_ID)

        assert result == mcp_data
        assert db.execute.await_count == 2
        db.commit.assert_awaited_once()

    async def test_raises_on_mcp_error_with_cache_miss(self, httpx_mock):
        db = _make_mock_session()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        db.execute.return_value = mock_result

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=db)
        with pytest.raises(MCPConnectorError, match="no cached brand guidelines"):
            await c.get_brand_guidelines(BRAND_ID)


# ---------------------------------------------------------------------------
# get_brand_assets – cache fallback on server unavailability
# ---------------------------------------------------------------------------


class TestGetBrandAssetsCacheFallback:
    """Tests for Requirement 4.5: Use cached assets when MCP unavailable.
    Tests for Requirement 4.6: Error when MCP unavailable and no cache.
    """

    async def test_returns_expired_cache_when_mcp_unavailable(self, httpx_mock):
        """When MCP is down and expired cache exists, return cached data."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "logos": [{"id": "old"}]}

        # First call: cache miss (non-expired lookup returns None)
        # Second call: expired cache hit (ignore_expiry lookup returns data)
        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=db)
        result = await c.get_brand_assets(BRAND_ID)

        assert result == expired_data
        assert db.execute.await_count == 2

    async def test_returns_expired_cache_on_connection_error(self, httpx_mock):
        """When MCP connection fails and expired cache exists, return cached data."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "logos": []}

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_exception(
            httpx.ConnectError("Connection refused"),
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
        )

        c = _make_connector(db=db)
        result = await c.get_brand_assets(BRAND_ID)

        assert result == expired_data

    async def test_raises_when_mcp_unavailable_and_no_cache(self, httpx_mock):
        """When MCP is down and no cache exists at all, raise MCPConnectorError."""
        db = _make_mock_session()

        # Both cache lookups return None
        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None
        db.execute.return_value = miss_result

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=db)
        with pytest.raises(MCPConnectorError, match="no cached brand assets"):
            await c.get_brand_assets(BRAND_ID)

    async def test_raises_when_mcp_unavailable_and_no_db_session(self, httpx_mock):
        """When MCP is down and no db session, raise MCPConnectorError."""
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=None)
        with pytest.raises(MCPConnectorError, match="no cached brand assets"):
            await c.get_brand_assets(BRAND_ID)

    async def test_logs_warning_on_fallback(self, httpx_mock, caplog):
        """When falling back to expired cache, a warning is logged."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "logos": []}

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_exception(
            httpx.ConnectError("Connection refused"),
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
        )

        c = _make_connector(db=db)
        import logging

        with caplog.at_level(logging.WARNING, logger="src.services.mcp_connector"):
            await c.get_brand_assets(BRAND_ID)

        assert "MCP server unavailable" in caplog.text
        assert "cached brand assets" in caplog.text


# ---------------------------------------------------------------------------
# get_brand_guidelines – cache fallback on server unavailability
# ---------------------------------------------------------------------------


class TestGetBrandGuidelinesCacheFallback:
    """Tests for Requirement 4.5: Use cached guidelines when MCP unavailable.
    Tests for Requirement 4.6: Error when MCP unavailable and no cache.
    """

    async def test_returns_expired_cache_when_mcp_unavailable(self, httpx_mock):
        """When MCP is down and expired cache exists, return cached data."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "visual_styles": [{"name": "old"}]}

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=db)
        result = await c.get_brand_guidelines(BRAND_ID)

        assert result == expired_data
        assert db.execute.await_count == 2

    async def test_returns_expired_cache_on_connection_error(self, httpx_mock):
        """When MCP connection fails and expired cache exists, return cached data."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "visual_styles": []}

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_exception(
            httpx.ConnectError("Connection refused"),
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
        )

        c = _make_connector(db=db)
        result = await c.get_brand_guidelines(BRAND_ID)

        assert result == expired_data

    async def test_raises_when_mcp_unavailable_and_no_cache(self, httpx_mock):
        """When MCP is down and no cache exists at all, raise MCPConnectorError."""
        db = _make_mock_session()

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None
        db.execute.return_value = miss_result

        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=db)
        with pytest.raises(MCPConnectorError, match="no cached brand guidelines"):
            await c.get_brand_guidelines(BRAND_ID)

    async def test_raises_when_mcp_unavailable_and_no_db_session(self, httpx_mock):
        """When MCP is down and no db session, raise MCPConnectorError."""
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            status_code=500,
            text="Internal Server Error",
        )

        c = _make_connector(db=None)
        with pytest.raises(MCPConnectorError, match="no cached brand guidelines"):
            await c.get_brand_guidelines(BRAND_ID)

    async def test_logs_warning_on_fallback(self, httpx_mock, caplog):
        """When falling back to expired cache, a warning is logged."""
        db = _make_mock_session()
        expired_data = {"brand_id": BRAND_ID, "visual_styles": []}

        miss_result = MagicMock()
        miss_result.scalar_one_or_none.return_value = None

        hit_result = MagicMock()
        hit_result.scalar_one_or_none.return_value = _make_cache_row(
            data=expired_data, expired=True
        )

        db.execute.side_effect = [miss_result, hit_result]

        httpx_mock.add_exception(
            httpx.ConnectError("Connection refused"),
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
        )

        c = _make_connector(db=db)
        import logging

        with caplog.at_level(logging.WARNING, logger="src.services.mcp_connector"):
            await c.get_brand_guidelines(BRAND_ID)

        assert "MCP server unavailable" in caplog.text
        assert "cached brand guidelines" in caplog.text
