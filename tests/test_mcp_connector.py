"""Tests for MCPConnector class."""

import pytest
import httpx

from src.services.mcp_connector import MCPConnector, MCPConnectorError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_SERVER = "http://mcp.test:9000"
BRAND_ID = "brand-abc-123"


def _make_connector(**kwargs) -> MCPConnector:
    """Create a connector without touching env-based settings."""
    return MCPConnector(
        server_url=kwargs.get("server_url", FAKE_SERVER),
        api_key=kwargs.get("api_key"),
        timeout_ms=kwargs.get("timeout_ms", 3000),
    )


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


class TestMCPConnectorInit:
    def test_uses_explicit_params(self):
        c = _make_connector(server_url="http://custom:1234", api_key="key-1", timeout_ms=5000)
        assert c.server_url == "http://custom:1234"
        assert c.api_key == "key-1"
        assert c.timeout_seconds == 5.0

    def test_strips_trailing_slash_from_url(self):
        c = _make_connector(server_url="http://host:80/")
        assert c.server_url == "http://host:80"

    def test_falls_back_to_settings(self, monkeypatch):
        monkeypatch.setenv("HF_API_TOKEN", "k")
        monkeypatch.setenv("MCP_SERVER_URL", "http://from-env:8080")
        import src.config
        src.config._settings = None
        try:
            c = MCPConnector()
            assert c.server_url == "http://from-env:8080"
            assert c.api_key is None
            assert c.timeout_seconds == 5.0  # default 5000ms
        finally:
            src.config._settings = None


# ---------------------------------------------------------------------------
# _fetch_from_mcp
# ---------------------------------------------------------------------------


class TestFetchFromMCP:
    @pytest.mark.asyncio
    async def test_successful_get(self, httpx_mock):
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            json={"logos": [], "colors": ["#fff"]},
        )
        c = _make_connector()
        result = await c._fetch_from_mcp(f"/brands/{BRAND_ID}/assets")
        assert result == {"logos": [], "colors": ["#fff"]}

    @pytest.mark.asyncio
    async def test_sends_auth_header_when_api_key_set(self, httpx_mock):
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/test",
            json={"ok": True},
        )
        c = _make_connector(api_key="secret-token")
        await c._fetch_from_mcp("/test")
        request = httpx_mock.get_request()
        assert request.headers["Authorization"] == "Bearer secret-token"

    @pytest.mark.asyncio
    async def test_no_auth_header_when_no_api_key(self, httpx_mock):
        httpx_mock.add_response(url=f"{FAKE_SERVER}/test", json={})
        c = _make_connector()
        await c._fetch_from_mcp("/test")
        request = httpx_mock.get_request()
        assert "Authorization" not in request.headers

    @pytest.mark.asyncio
    async def test_passes_query_params(self, httpx_mock):
        httpx_mock.add_response(json={"results": []})
        c = _make_connector()
        await c._fetch_from_mcp("/search", params={"q": "logo"})
        request = httpx_mock.get_request()
        assert request.url.params["q"] == "logo"

    @pytest.mark.asyncio
    async def test_raises_on_http_error(self, httpx_mock):
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/bad",
            status_code=500,
            text="Internal Server Error",
        )
        c = _make_connector()
        with pytest.raises(MCPConnectorError, match="MCP server error 500"):
            await c._fetch_from_mcp("/bad")

    @pytest.mark.asyncio
    async def test_raises_on_connection_error(self, httpx_mock):
        httpx_mock.add_exception(
            httpx.ConnectError("Connection refused"),
            url=f"{FAKE_SERVER}/down",
        )
        c = _make_connector()
        with pytest.raises(MCPConnectorError, match="MCP server unreachable"):
            await c._fetch_from_mcp("/down")


# ---------------------------------------------------------------------------
# get_brand_assets / get_brand_guidelines
# ---------------------------------------------------------------------------


class TestGetBrandAssets:
    @pytest.mark.asyncio
    async def test_returns_assets_dict(self, httpx_mock):
        payload = {
            "brand_id": BRAND_ID,
            "logos": [{"id": "l1", "url": "http://img/logo.png", "variant": "primary"}],
            "color_palette": {"primary": ["#000"]},
        }
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/assets",
            json=payload,
        )
        c = _make_connector()
        result = await c.get_brand_assets(BRAND_ID)
        assert result["brand_id"] == BRAND_ID
        assert len(result["logos"]) == 1


class TestGetBrandGuidelines:
    @pytest.mark.asyncio
    async def test_returns_guidelines_dict(self, httpx_mock):
        payload = {
            "brand_id": BRAND_ID,
            "visual_styles": [{"name": "modern", "description": "Clean lines"}],
            "prohibited_elements": ["clip-art"],
        }
        httpx_mock.add_response(
            url=f"{FAKE_SERVER}/brands/{BRAND_ID}/guidelines",
            json=payload,
        )
        c = _make_connector()
        result = await c.get_brand_guidelines(BRAND_ID)
        assert result["brand_id"] == BRAND_ID
        assert result["prohibited_elements"] == ["clip-art"]
