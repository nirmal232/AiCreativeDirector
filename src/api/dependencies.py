"""FastAPI dependency injection for the AI Creative Director API.

Provides dependency functions for database sessions, the CreativeDirector
service, and the ImageRepository.

Validates: Requirements 5.1
"""

from __future__ import annotations

from typing import AsyncGenerator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import async_session_maker
from src.repositories.image_repository import ImageRepository
from src.services.creative_director import CreativeDirector


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for database session injection."""
    async with async_session_maker() as session:
        try:
            yield session
        finally:
            await session.close()


async def get_creative_director(
    db: AsyncSession = Depends(get_db),
) -> CreativeDirector:
    """Dependency for CreativeDirector service injection."""
    return CreativeDirector(db)


async def get_image_repository(
    db: AsyncSession = Depends(get_db),
) -> ImageRepository:
    """Dependency for ImageRepository injection."""
    return ImageRepository(db)
