"""Smoke tests for API request/response schemas."""

import base64
from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    ProductSubmission,
    ImageFiltersRequest,
    WorkflowResumeRequest,
    BackgroundRecommendation,
    CompositionResponse,
    FeedbackItem,
    ComplianceFeedback,
    EvaluationResponse,
    ImageResponse,
    WorkflowError,
    WorkflowStatusResponse,
    WorkflowResultResponse,
    ImageListResponse,
)
from src.models.enums import CameraAngle, LightingStyle, WorkflowStage


# ---------------------------------------------------------------------------
# Request model tests
# ---------------------------------------------------------------------------

class TestProductSubmission:
    def test_valid_submission(self):
        img = base64.b64encode(b"fake-image").decode()
        ps = ProductSubmission(
            image=img,
            name="Widget",
            brand_id=uuid4(),
        )
        assert ps.name == "Widget"
        assert ps.description is None

    def test_invalid_base64_rejected(self):
        with pytest.raises(ValidationError):
            ProductSubmission(
                image="!!!not-base64!!!",
                name="Widget",
                brand_id=uuid4(),
            )

    def test_empty_name_rejected(self):
        img = base64.b64encode(b"x").decode()
        with pytest.raises(ValidationError):
            ProductSubmission(image=img, name="", brand_id=uuid4())

    def test_name_too_long_rejected(self):
        img = base64.b64encode(b"x").decode()
        with pytest.raises(ValidationError):
            ProductSubmission(image=img, name="a" * 101, brand_id=uuid4())


class TestImageFiltersRequest:
    def test_defaults(self):
        f = ImageFiltersRequest()
        assert f.min_score is None
        assert f.approved_only is False

    def test_score_bounds(self):
        f = ImageFiltersRequest(min_score=0, max_score=100)
        assert f.min_score == 0
        assert f.max_score == 100

    def test_invalid_score_rejected(self):
        with pytest.raises(ValidationError):
            ImageFiltersRequest(min_score=-1)
        with pytest.raises(ValidationError):
            ImageFiltersRequest(max_score=101)


class TestWorkflowResumeRequest:
    def test_default(self):
        r = WorkflowResumeRequest()
        assert r.force_restart is False

    def test_force_restart(self):
        r = WorkflowResumeRequest(force_restart=True)
        assert r.force_restart is True


# ---------------------------------------------------------------------------
# Response model tests
# ---------------------------------------------------------------------------

def _make_feedback():
    item = FeedbackItem(score=80, issues=[], suggestions=[])
    return ComplianceFeedback(
        color_accuracy=item,
        composition_alignment=item,
        style_consistency=item,
        overall_notes="OK",
    )


class TestCompositionResponse:
    def test_valid(self):
        cr = CompositionResponse(
            id=uuid4(),
            camera_angle=CameraAngle.EYE_LEVEL,
            lighting_style=LightingStyle.NATURAL,
            background=BackgroundRecommendation(type="solid", description="White"),
            prop_suggestions=["plant"],
            style_notes="Minimal",
        )
        assert cr.camera_angle == CameraAngle.EYE_LEVEL


class TestEvaluationResponse:
    def test_valid(self):
        er = EvaluationResponse(
            image_id=uuid4(),
            score=85,
            approved=True,
            feedback=_make_feedback(),
        )
        assert er.approved is True

    def test_score_out_of_range(self):
        with pytest.raises(ValidationError):
            EvaluationResponse(
                image_id=uuid4(),
                score=101,
                approved=True,
                feedback=_make_feedback(),
            )


class TestImageResponse:
    def test_valid(self):
        now = datetime.utcnow()
        ir = ImageResponse(
            id=uuid4(),
            workflow_id=uuid4(),
            product_id=uuid4(),
            composition_id=uuid4(),
            provider="huggingface",
            storage_path="/images/test.png",
            created_at=now,
            updated_at=now,
        )
        assert ir.provider == "huggingface"
        assert ir.evaluation is None


class TestWorkflowStatusResponse:
    def test_valid(self):
        now = datetime.utcnow()
        ws = WorkflowStatusResponse(
            workflow_id=uuid4(),
            stage=WorkflowStage.ANALYSIS,
            progress=25,
            current_agent="CompositionAnalyst",
            started_at=now,
            updated_at=now,
        )
        assert ws.progress == 25


class TestWorkflowResultResponse:
    def test_valid(self):
        wr = WorkflowResultResponse(
            workflow_id=uuid4(),
            status="completed",
            images=[],
            errors=[],
        )
        assert wr.status == "completed"


class TestImageListResponse:
    def test_valid(self):
        ilr = ImageListResponse(images=[], total=0, page=1, page_size=20)
        assert ilr.total == 0
