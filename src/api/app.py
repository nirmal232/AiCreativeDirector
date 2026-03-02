"""FastAPI application configuration for the AI Creative Director API.

Provides the FastAPI app instance with lifespan management for database
and checkpointer initialization, and OpenAPI documentation.

Validates: Requirements 5.1
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.errors import register_exception_handlers
from src.models.database import Base, engine, close_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown.

    On startup: creates database tables.
    On shutdown: disposes of the database engine.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    await close_db()


app = FastAPI(
    title="AI Creative Director API",
    description="Multi-agent system for automated product imagery creation",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Import and include route modules after app creation to avoid circular imports
from src.api.routes import images, products, workflows  # noqa: E402

app.include_router(products.router)
app.include_router(workflows.router)
app.include_router(images.router)

register_exception_handlers(app)
