"""Enums for AI Creative Director domain models."""

from enum import Enum


class CameraAngle(str, Enum):
    """Camera angle options for product photography compositions."""
    
    EYE_LEVEL = "eye-level"
    HIGH_ANGLE = "high-angle"
    LOW_ANGLE = "low-angle"
    BIRDS_EYE = "birds-eye"
    DUTCH_ANGLE = "dutch-angle"
    CLOSE_UP = "close-up"
    WIDE_SHOT = "wide-shot"


class LightingStyle(str, Enum):
    """Lighting style options for product photography compositions."""
    
    NATURAL = "natural"
    STUDIO = "studio"
    DRAMATIC = "dramatic"
    SOFT = "soft"
    BACKLIT = "backlit"
    RIM_LIGHT = "rim-light"


class ExportFormat(str, Enum):
    """Supported image export formats."""
    
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"


class WorkflowStage(str, Enum):
    """Workflow execution stages."""
    
    ANALYSIS = "analysis"
    GENERATION = "generation"
    EVALUATION = "evaluation"
    COMPLETED = "completed"
    FAILED = "failed"
