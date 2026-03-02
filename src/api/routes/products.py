"""Product submission endpoint.

Validates: Requirements 5.1
"""

from __future__ import annotations

import base64
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_creative_director
from src.api.schemas import ProductSubmission, WorkflowResultResponse
from src.models.domain import Product
from src.services.creative_director import CreativeDirector

router = APIRouter(tags=["Products"])


@router.post(
    "/products",
    response_model=WorkflowResultResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a product for processing",
    description="Initiates the complete workflow: analysis, generation, and evaluation",
)
async def submit_product(
    submission: ProductSubmission,
    creative_director: CreativeDirector = Depends(get_creative_director),
) -> WorkflowResultResponse:
    """Submit a product for AI-powered imagery creation."""
    try:
        result = await creative_director.submit_product(
            product=Product(
                id=uuid4(),
                image=base64.b64decode(submission.image),
                name=submission.name,
                description=submission.description,
                category=submission.category,
            ),
            brand_id=str(submission.brand_id),
        )
        return WorkflowResultResponse(**result.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
