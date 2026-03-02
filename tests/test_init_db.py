"""Tests for the database initialization script."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from scripts.init_db import init_database


@pytest.mark.asyncio
async def test_init_database_creates_tables():
    """init_database should call Base.metadata.create_all via the engine."""
    mock_conn = MagicMock()
    mock_conn.run_sync = AsyncMock()

    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_ctx.__aexit__ = AsyncMock(return_value=False)

    with patch("scripts.init_db.engine") as mock_engine:
        mock_engine.url = "postgresql+asyncpg://test@localhost/test"
        mock_engine.begin.return_value = mock_ctx
        await init_database()

    mock_conn.run_sync.assert_called_once()


def test_init_db_imports_all_models():
    """The script module should import all ORM models so they register with Base."""
    import scripts.init_db as mod

    # Verify the model classes are accessible in the module's namespace
    assert hasattr(mod, "ImageRecord")
    assert hasattr(mod, "AuditRecord")
    assert hasattr(mod, "BrandAssetCache")


def test_init_db_registers_tables_in_metadata():
    """All expected tables should be present in Base.metadata after import."""
    from src.models.database import Base

    table_names = set(Base.metadata.tables.keys())
    assert "image_records" in table_names
    assert "audit_records" in table_names
    assert "brand_asset_cache" in table_names
