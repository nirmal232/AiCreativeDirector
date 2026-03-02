"""Workflow status and resume endpoints.

Validates: Requirements 5.5, 5.6
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_creative_director
from src.api.schemas import (
    WorkflowResumeRequest,
    WorkflowResultResponse,
    WorkflowStatusResponse,
)
from src.services.creative_director import CreativeDirector

router = APIRouter(tags=["Workflows"])


@router.get(
    "/workflows/{workflow_id}/status",
    response_model=WorkflowStatusResponse,
    summary="Get workflow status",
    description="Retrieve the current status and progress of a workflow",
)
async def get_workflow_status(
    workflow_id: UUID,
    creative_director: CreativeDirector = Depends(get_creative_director),
) -> WorkflowStatusResponse:
    """Get the current status of a workflow."""
    try:
        wf_status = await creative_director.get_workflow_status(str(workflow_id))
        if wf_status is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Workflow {workflow_id} not found",
            )
        return WorkflowStatusResponse(**wf_status.model_dump())
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@router.post(
    "/workflows/{workflow_id}/resume",
    response_model=WorkflowResultResponse,
    summary="Resume a failed workflow",
    description="Resume a failed workflow from its last checkpoint",
)
async def resume_workflow(
    workflow_id: UUID,
    request: WorkflowResumeRequest = WorkflowResumeRequest(),
    creative_director: CreativeDirector = Depends(get_creative_director),
) -> WorkflowResultResponse:
    """Resume a failed workflow from its last checkpoint."""
    try:
        result = await creative_director.resume_workflow(
            str(workflow_id),
            force_restart=request.force_restart,
        )
        return WorkflowResultResponse(**result.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow {workflow_id} not found",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
