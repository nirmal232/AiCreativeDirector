"""Smoke tests for application configuration."""

from src.config import Settings, get_storage_config


class TestSettings:
    def test_settings_with_env_override(self, monkeypatch):
        monkeypatch.setenv("HF_API_TOKEN", "test-token")
        monkeypatch.setenv("MCP_SERVER_URL", "http://localhost:8080")
        s = Settings()
        assert s.hf_api_token == "test-token"
        assert s.mcp_server_url == "http://localhost:8080"
        assert s.storage_type == "local"
        assert s.hf_model == "mistralai/Mistral-7B-Instruct-v0.3"

    def test_get_storage_config(self, monkeypatch):
        monkeypatch.setenv("HF_API_TOKEN", "test-token")
        monkeypatch.setenv("MCP_SERVER_URL", "http://localhost:8080")
        # Reset singleton so our env vars take effect
        import src.config
        src.config._settings = None
        cfg = get_storage_config()
        assert cfg["type"] == "local"
        assert "local_path" in cfg
        # Clean up singleton
        src.config._settings = None
