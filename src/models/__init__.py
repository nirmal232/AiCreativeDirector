"""SQLAlchemy ORM models and Pydantic domain models for AI Creative Director."""

from src.models.database import (
    Base,
    engine,
    async_session_maker,
    get_db_session,
    init_db,
    close_db,
    DATABASE_URL,
)
from src.models.image_record import ImageRecord
from src.models.audit_record import AuditRecord
from src.models.brand_cache import BrandAssetCache

# Enums
from src.models.enums import (
    CameraAngle,
    LightingStyle,
    ExportFormat,
    WorkflowStage,
)

# Domain models (dataclasses)
from src.models.domain import (
    Product,
    Composition,
    GeneratedImage,
    EvaluatedImage,
    # Pydantic models
    Dimensions,
    ProductAttributes,
    BackgroundRecommendation,
    FeedbackItem,
    ComplianceFeedback,
    EvaluationResult,
    ImageMetadata,
    WorkflowError,
    GenerationError,
    WorkflowResult,
    WorkflowStatus,
    ImageFilters,
)

# Brand models
from src.models.brand import (
    Logo,
    Font,
    ReferenceImage,
    ColorPalette,
    BrandAssets,
    VisualStyle,
    ColorRule,
    TypographyRule,
    ImageryStandard,
    BrandGuidelines,
)

__all__ = [
    # Database
    "Base",
    "engine",
    "async_session_maker",
    "get_db_session",
    "init_db",
    "close_db",
    "DATABASE_URL",
    # ORM Models
    "ImageRecord",
    "AuditRecord",
    "BrandAssetCache",
    # Enums
    "CameraAngle",
    "LightingStyle",
    "ExportFormat",
    "WorkflowStage",
    # Domain dataclasses
    "Product",
    "Composition",
    "GeneratedImage",
    "EvaluatedImage",
    # Domain Pydantic models
    "Dimensions",
    "ProductAttributes",
    "BackgroundRecommendation",
    "FeedbackItem",
    "ComplianceFeedback",
    "EvaluationResult",
    "ImageMetadata",
    "WorkflowError",
    "GenerationError",
    "WorkflowResult",
    "WorkflowStatus",
    "ImageFilters",
    # Brand models
    "Logo",
    "Font",
    "ReferenceImage",
    "ColorPalette",
    "BrandAssets",
    "VisualStyle",
    "ColorRule",
    "TypographyRule",
    "ImageryStandard",
    "BrandGuidelines",
]
