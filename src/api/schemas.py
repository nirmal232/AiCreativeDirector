"""API request and response models for the AI Creative Director system.

This module contains Pydantic models for validating API requests and responses.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Literal, Optional
from datetime import datetime
from uuid import UUID
import base64

from src.models.enums import CameraAngle, LightingStyle, WorkflowStage


class ProductSubmission(BaseModel):
    """Request model for submitting a product for processing.
    
    Validates: Requirements 1.1 - Product submission to the Creative Director System
    """
    image: str = Field(..., description="Base64-encoded product image")
    name: str = Field(..., min_length=1, max_length=100, description="Product name")
    description: Optional[str] = Field(None, max_length=500, description="Product description")
    category: Optional[str] = Field(None, description="Product category")
    brand_id: UUID = Field(..., description="Brand ID for retrieving brand assets")

    @validator("image")
    def validate_base64_image(cls, v):
        """Validate that the image is a valid base64-encoded string."""
        try:
            base64.b64decode(v)
        except Exception:
            raise ValueError("Invalid base64-encoded image")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                "name": "Premium Headphones",
                "description": "Wireless noise-canceling headphones",
                "category": "electronics",
                "brand_id": "550e8400-e29b-41d4-a716-446655440000"
            }
        }


class ImageFiltersRequest(BaseModel):
    """Query parameters for filtering images.
    
    Validates: Requirements 6.2 - Retrieval of images filtered by score, date, or product
    """
    min_score: Optional[int] = Field(None, ge=0, le=100, description="Minimum evaluation score")
    max_score: Optional[int] = Field(None, ge=0, le=100, description="Maximum evaluation score")
    start_date: Optional[datetime] = Field(None, description="Filter images created after this date")
    end_date: Optional[datetime] = Field(None, description="Filter images created before this date")
    product_id: Optional[UUID] = Field(None, description="Filter by product ID")
    approved_only: bool = Field(False, description="Return only approved images")


class WorkflowResumeRequest(BaseModel):
    """Request model for resuming a failed workflow."""
    force_restart: bool = Field(False, description="Force restart from beginning instead of checkpoint")


# Response Models


class BackgroundRecommendation(BaseModel):
    """Background recommendation for a composition."""
    
    type: str
    color: Optional[str] = None
    description: str


class CompositionResponse(BaseModel):
    """Response model for a composition suggestion.
    
    Validates: Requirements 1.3 - Composition includes camera angle, lighting, background, props
    """
    
    id: UUID
    camera_angle: CameraAngle
    lighting_style: LightingStyle
    background: BackgroundRecommendation
    prop_suggestions: List[str]
    style_notes: str


class FeedbackItem(BaseModel):
    """Individual feedback item with score, issues, and suggestions.
    
    Validates: Requirements 3.3, 3.4 - Specific feedback on compliance issues
    """
    
    score: int = Field(..., ge=0, le=100)
    issues: List[str]
    suggestions: List[str]


class ComplianceFeedback(BaseModel):
    """Compliance feedback for brand evaluation.
    
    Validates: Requirements 3.4 - Feedback on color accuracy, composition alignment, style consistency
    """
    
    color_accuracy: FeedbackItem
    composition_alignment: FeedbackItem
    style_consistency: FeedbackItem
    overall_notes: str


class EvaluationResponse(BaseModel):
    """Response model for image evaluation results.
    
    Validates: Requirements 3.3 - Evaluation score for each generated image
    """
    
    image_id: UUID
    score: int = Field(..., ge=0, le=100)
    approved: bool
    feedback: ComplianceFeedback


class ImageResponse(BaseModel):
    """Response model for a single image.
    
    Validates: Requirements 5.4 - Image with evaluation results
    """
    
    id: UUID
    workflow_id: UUID
    product_id: UUID
    composition_id: UUID
    provider: str
    storage_path: str
    evaluation: Optional[EvaluationResponse] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class WorkflowError(BaseModel):
    """Error information for workflow failures.
    
    Validates: Requirements 5.5 - Error tracking during workflow
    """
    
    stage: str
    agent: str
    message: str
    timestamp: datetime
    recoverable: bool


class WorkflowStatusResponse(BaseModel):
    """Response model for workflow status.
    
    Validates: Requirements 5.5 - Workflow progress and status updates
    """
    
    workflow_id: UUID
    stage: WorkflowStage
    progress: int = Field(..., ge=0, le=100)
    current_agent: str
    started_at: datetime
    updated_at: datetime


class WorkflowResultResponse(BaseModel):
    """Response model for completed workflow.
    
    Validates: Requirements 5.4 - Ranked list of images sorted by evaluation score
    """
    
    workflow_id: UUID
    status: Literal["completed", "partial_failure", "failed"]
    images: List[ImageResponse]
    errors: List[WorkflowError]


class ImageListResponse(BaseModel):
    """Response model for image list.
    
    Validates: Requirements 5.4 - Paginated list of images
    """
    
    images: List[ImageResponse]
    total: int
    page: int
    page_size: int
