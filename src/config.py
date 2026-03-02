"""Application configuration using pydantic-settings."""

from pydantic_settings import BaseSettings
from typing import Literal, Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database
    database_url: str = "postgresql+asyncpg://user:password@localhost:5432/ai_creative_director"
    
    # LangChain / HuggingFace
    hf_api_token: str
    hf_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    hf_image_model: str = "black-forest-labs/FLUX.1-schnell"
    
    # MCP
    mcp_server_url: str
    mcp_api_key: Optional[str] = None
    mcp_cache_ttl_seconds: int = 3600
    mcp_connection_timeout_ms: int = 5000
    
    # Storage
    storage_type: Literal["local", "s3"] = "local"
    storage_local_path: str = "./data/images"
    storage_s3_bucket: Optional[str] = None
    storage_s3_region: Optional[str] = None
    
    # External APIs (none needed — HuggingFace uses HF_API_TOKEN above)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton instance for caching
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get application settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_storage_config() -> dict:
    """Get storage configuration from settings."""
    settings = get_settings()
    return {
        "type": settings.storage_type,
        "local_path": settings.storage_local_path,
        "s3_bucket": settings.storage_s3_bucket,
        "s3_region": settings.storage_s3_region
    }
