"""Image retrieval and export endpoints.

Validates: Requirements 6.1, 6.2, 6.3
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from src.api.dependencies import get_creative_director, get_image_repository
from src.api.schemas import ImageListResponse, ImageResponse
from src.models.domain import ImageFilters
from src.models.enums import ExportFormat
from src.repositories.image_repository import ImageRepository
from src.services.creative_director import CreativeDirector

router = APIRouter(tags=["Images"])


@router.get(
    "/images",
    response_model=ImageListResponse,
    summary="List images with filters",
    description="Retrieve images with optional filtering by score, date, product, or approval status",
)
async def list_images(
    min_score: Optional[int] = Query(None, ge=0, le=100, description="Minimum evaluation score"),
    max_score: Optional[int] = Query(None, ge=0, le=100, description="Maximum evaluation score"),
    start_date: Optional[datetime] = Query(None, description="Filter images created after this date"),
    end_date: Optional[datetime] = Query(None, description="Filter images created before this date"),
    product_id: Optional[UUID] = Query(None, description="Filter by product ID"),
    approved_only: bool = Query(False, description="Return only approved images"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    image_repository: ImageRepository = Depends(get_image_repository),
) -> ImageListResponse:
    """List images with optional filters and pagination."""
    filters = ImageFilters(
        min_score=min_score,
        max_score=max_score,
        start_date=start_date,
        end_date=end_date,
        product_id=str(product_id) if product_id else None,
        approved_only=approved_only,
    )

    images, total = await image_repository.find_with_filters(filters, page, page_size)

    return ImageListResponse(
        images=[ImageResponse.model_validate(img, from_attributes=True) for img in images],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/images/{image_id}",
    response_model=ImageResponse,
    summary="Get specific image",
    description="Retrieve details for a specific image by ID",
)
async def get_image(
    image_id: UUID,
    image_repository: ImageRepository = Depends(get_image_repository),
) -> ImageResponse:
    """Get details for a specific image."""
    image = await image_repository.find_by_id(str(image_id))
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image {image_id} not found",
        )
    return ImageResponse.model_validate(image, from_attributes=True)


@router.get(
    "/images/{image_id}/export",
    summary="Export image in specified format",
    description="Download an approved image in PNG, JPEG, or WebP format",
    responses={
        200: {
            "content": {
                "image/png": {},
                "image/jpeg": {},
                "image/webp": {},
            }
        }
    },
)
async def export_image(
    image_id: UUID,
    format: ExportFormat = Query(ExportFormat.PNG, description="Export format"),
    creative_director: CreativeDirector = Depends(get_creative_director),
) -> StreamingResponse:
    """Export an approved image in the specified format."""
    try:
        image_data = await creative_director.export_image(str(image_id), format.value)

        media_types = {
            ExportFormat.PNG: "image/png",
            ExportFormat.JPEG: "image/jpeg",
            ExportFormat.WEBP: "image/webp",
        }

        return StreamingResponse(
            io.BytesIO(image_data),
            media_type=media_types[format],
            headers={
                "Content-Disposition": f"attachment; filename={image_id}.{format.value}"
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image {image_id} not found",
        )
