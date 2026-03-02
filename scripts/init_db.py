"""Database initialization script for AI Creative Director.

Standalone script to create all database tables. Can be run directly
to initialize or reset the database schema.

Usage:
    python -m scripts.init_db
    python scripts/init_db.py
"""

import asyncio
import sys

from src.models.database import Base, engine

# Import all models so they register with Base.metadata
from src.models.image_record import ImageRecord  # noqa: F401
from src.models.audit_record import AuditRecord  # noqa: F401
from src.models.brand_cache import BrandAssetCache  # noqa: F401


async def init_database() -> None:
    """Create all database tables defined in the ORM models."""
    print("Initializing AI Creative Director database...")
    print(f"Database URL: {engine.url}")
    print("Creating tables:")
    for table_name in Base.metadata.tables:
        print(f"  - {table_name}")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    print("Database initialization complete.")


if __name__ == "__main__":
    try:
        asyncio.run(init_database())
    except Exception as exc:
        print(f"Error initializing database: {exc}", file=sys.stderr)
        sys.exit(1)
