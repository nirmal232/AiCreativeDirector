"""SQLAlchemy model for brand asset cache."""

from datetime import datetime
from sqlalchemy import Column, String, DateTime
from sqlalchemy.dialects.postgresql import UUID, JSONB

from src.models.database import Base


class BrandAssetCache(Base):
    """SQLAlchemy model for caching brand assets from MCP.
    
    Caches brand assets and guidelines retrieved from the MCP server
    to reduce API calls and provide fallback when server is unavailable.
    """
    __tablename__ = "brand_asset_cache"
    
    # Composite primary key: brand_id + cache_type
    brand_id = Column(UUID(as_uuid=True), primary_key=True)
    cache_type = Column(String(20), primary_key=True)  # e.g., "assets", "guidelines"
    
    # Cached data
    data = Column(JSONB, nullable=False)
    
    # Cache timestamps
    cached_at = Column(
        DateTime(timezone=True),
        default=datetime.utcnow
    )
    expires_at = Column(
        DateTime(timezone=True),
        nullable=False,
        index=True
    )
    
    def __repr__(self) -> str:
        return (
            f"<BrandAssetCache(brand_id={self.brand_id}, "
            f"cache_type={self.cache_type}, expires_at={self.expires_at})>"
        )
    
    def is_expired(self) -> bool:
        """Check if the cache entry has expired."""
        return datetime.utcnow().replace(tzinfo=self.expires_at.tzinfo) > self.expires_at
