"""Tests for FastAPI API endpoints.

Covers:
- POST /products (17.3)
- GET /workflows/{workflow_id}/status (17.4)
- POST /workflows/{workflow_id}/resume (17.5)
- GET /images (17.6)
- GET /images/{image_id} (17.7)
- GET /images/{image_id}/export (17.8)
- App configuration and dependency injection (17.1, 17.2)
"""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.api.dependencies import get_creative_director, get_image_repository
from src.api.routes import images, products, workflows
from src.models.domain import WorkflowResult, WorkflowStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_test_png_bytes() -> bytes:
    img = Image.new("RGBA", (2, 2), color=(255, 0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_image_record(
    image_id=None,
    workflow_id=None,
    product_id=None,
    score=80,
    approved=True,
):
    """Create a SimpleNamespace mimicking an ImageRecord for model_validate."""
    from types import SimpleNamespace

    return SimpleNamespace(
        id=image_id or uuid4(),
        workflow_id=workflow_id or uuid4(),
        product_id=product_id or uuid4(),
        composition_id=uuid4(),
        provider="huggingface",
        storage_path="/images/test.png",
        evaluation=None,  # Keep it simple – no nested EvaluationResponse
        created_at=datetime(2024, 1, 1),
        updated_at=datetime(2024, 1, 1),
    )


def _create_test_app() -> FastAPI:
    """Create a FastAPI app for testing without the real lifespan (no DB)."""

    @asynccontextmanager
    async def _noop_lifespan(app: FastAPI):
        yield

    test_app = FastAPI(lifespan=_noop_lifespan)
    test_app.include_router(products.router)
    test_app.include_router(workflows.router)
    test_app.include_router(images.router)
    return test_app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_creative_director():
    return AsyncMock()


@pytest.fixture
def mock_image_repository():
    return AsyncMock()


@pytest.fixture
def client(mock_creative_director, mock_image_repository):
    """Create a TestClient with mocked dependencies."""
    test_app = _create_test_app()

    test_app.dependency_overrides[get_creative_director] = lambda: mock_creative_director
    test_app.dependency_overrides[get_image_repository] = lambda: mock_image_repository

    with TestClient(test_app, raise_server_exceptions=False) as c:
        yield c


# ===========================================================================
# 17.1 – App configuration
# ===========================================================================


class TestAppConfiguration:
    def test_app_has_correct_title(self):
        from src.api.app import app
        assert app.title == "AI Creative Director API"

    def test_app_has_version(self):
        from src.api.app import app
        assert app.version == "1.0.0"

    def test_app_has_docs_url(self):
        from src.api.app import app
        assert app.docs_url == "/docs"

    def test_app_has_redoc_url(self):
        from src.api.app import app
        assert app.redoc_url == "/redoc"


# ===========================================================================
# 17.3 – POST /products
# ===========================================================================


class TestSubmitProduct:
    def test_successful_submission(self, client, mock_creative_director):
        wf_id = uuid4()
        mock_creative_director.submit_product.return_value = WorkflowResult(
            workflow_id=str(wf_id),
            status="completed",
            images=[],
            errors=[],
        )

        img_b64 = base64.b64encode(b"fake-image").decode()
        response = client.post(
            "/products",
            json={
                "image": img_b64,
                "name": "Widget",
                "brand_id": str(uuid4()),
            },
        )

        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "completed"
        assert data["workflow_id"] == str(wf_id)

    def test_invalid_base64_returns_422(self, client):
        response = client.post(
            "/products",
            json={
                "image": "!!!not-base64!!!",
                "name": "Widget",
                "brand_id": str(uuid4()),
            },
        )
        assert response.status_code == 422

    def test_missing_name_returns_422(self, client):
        img_b64 = base64.b64encode(b"fake").decode()
        response = client.post(
            "/products",
            json={
                "image": img_b64,
                "brand_id": str(uuid4()),
            },
        )
        assert response.status_code == 422

    def test_value_error_returns_400(self, client, mock_creative_director):
        mock_creative_director.submit_product.side_effect = ValueError("bad input")

        img_b64 = base64.b64encode(b"fake").decode()
        response = client.post(
            "/products",
            json={
                "image": img_b64,
                "name": "Widget",
                "brand_id": str(uuid4()),
            },
        )
        assert response.status_code == 400
        assert "bad input" in response.json()["detail"]

    def test_unexpected_error_returns_500(self, client, mock_creative_director):
        mock_creative_director.submit_product.side_effect = RuntimeError("boom")

        img_b64 = base64.b64encode(b"fake").decode()
        response = client.post(
            "/products",
            json={
                "image": img_b64,
                "name": "Widget",
                "brand_id": str(uuid4()),
            },
        )
        assert response.status_code == 500


# ===========================================================================
# 17.4 – GET /workflows/{workflow_id}/status
# ===========================================================================


class TestGetWorkflowStatus:
    def test_returns_status(self, client, mock_creative_director):
        wf_id = uuid4()
        now = datetime(2024, 1, 1)
        mock_creative_director.get_workflow_status.return_value = WorkflowStatus(
            workflow_id=str(wf_id),
            stage="generation",
            progress=50,
            current_agent="ImageGenerator",
            started_at=now,
            updated_at=now,
        )

        response = client.get(f"/workflows/{wf_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["stage"] == "generation"
        assert data["progress"] == 50

    def test_not_found_returns_404(self, client, mock_creative_director):
        mock_creative_director.get_workflow_status.return_value = None

        response = client.get(f"/workflows/{uuid4()}/status")
        assert response.status_code == 404

    def test_internal_error_returns_500(self, client, mock_creative_director):
        mock_creative_director.get_workflow_status.side_effect = RuntimeError("db down")

        response = client.get(f"/workflows/{uuid4()}/status")
        assert response.status_code == 500


# ===========================================================================
# 17.5 – POST /workflows/{workflow_id}/resume
# ===========================================================================


class TestResumeWorkflow:
    def test_resume_success(self, client, mock_creative_director):
        wf_id = uuid4()
        mock_creative_director.resume_workflow.return_value = WorkflowResult(
            workflow_id=str(wf_id),
            status="completed",
            images=[],
            errors=[],
        )

        response = client.post(f"/workflows/{wf_id}/resume")

        assert response.status_code == 200
        assert response.json()["status"] == "completed"

    def test_resume_with_force_restart(self, client, mock_creative_director):
        wf_id = uuid4()
        mock_creative_director.resume_workflow.return_value = WorkflowResult(
            workflow_id=str(wf_id),
            status="completed",
            images=[],
            errors=[],
        )

        response = client.post(
            f"/workflows/{wf_id}/resume",
            json={"force_restart": True},
        )

        assert response.status_code == 200
        mock_creative_director.resume_workflow.assert_called_once()

    def test_not_found_returns_404(self, client, mock_creative_director):
        mock_creative_director.resume_workflow.side_effect = FileNotFoundError("not found")

        response = client.post(f"/workflows/{uuid4()}/resume")
        assert response.status_code == 404

    def test_value_error_returns_400(self, client, mock_creative_director):
        mock_creative_director.resume_workflow.side_effect = ValueError("bad state")

        response = client.post(f"/workflows/{uuid4()}/resume")
        assert response.status_code == 400


# ===========================================================================
# 17.6 – GET /images
# ===========================================================================


class TestListImages:
    def test_list_images_default(self, client, mock_image_repository):
        records = [_mock_image_record(), _mock_image_record()]
        mock_image_repository.find_with_filters.return_value = (records, 2)

        response = client.get("/images")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert data["page"] == 1
        assert data["page_size"] == 20
        assert len(data["images"]) == 2

    def test_list_images_with_filters(self, client, mock_image_repository):
        mock_image_repository.find_with_filters.return_value = ([], 0)

        response = client.get(
            "/images",
            params={
                "min_score": 70,
                "max_score": 100,
                "approved_only": True,
                "page": 2,
                "page_size": 10,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["page"] == 2
        assert data["page_size"] == 10

    def test_list_images_with_product_id(self, client, mock_image_repository):
        pid = uuid4()
        mock_image_repository.find_with_filters.return_value = ([], 0)

        response = client.get("/images", params={"product_id": str(pid)})

        assert response.status_code == 200

    def test_invalid_score_returns_422(self, client):
        response = client.get("/images", params={"min_score": -1})
        assert response.status_code == 422

    def test_invalid_page_returns_422(self, client):
        response = client.get("/images", params={"page": 0})
        assert response.status_code == 422


# ===========================================================================
# 17.7 – GET /images/{image_id}
# ===========================================================================


class TestGetImage:
    def test_returns_image(self, client, mock_image_repository):
        img_id = uuid4()
        record = _mock_image_record(image_id=img_id)
        mock_image_repository.find_by_id.return_value = record

        response = client.get(f"/images/{img_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == str(img_id)
        assert data["provider"] == "huggingface"

    def test_not_found_returns_404(self, client, mock_image_repository):
        mock_image_repository.find_by_id.return_value = None

        response = client.get(f"/images/{uuid4()}")
        assert response.status_code == 404


# ===========================================================================
# 17.8 – GET /images/{image_id}/export
# ===========================================================================


class TestExportImage:
    def test_export_png(self, client, mock_creative_director):
        img_id = uuid4()
        png_bytes = _create_test_png_bytes()
        mock_creative_director.export_image.return_value = png_bytes

        response = client.get(f"/images/{img_id}/export", params={"format": "png"})

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert f"{img_id}.png" in response.headers.get("content-disposition", "")

    def test_export_jpeg(self, client, mock_creative_director):
        img_id = uuid4()
        img = Image.new("RGB", (2, 2), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        mock_creative_director.export_image.return_value = buf.getvalue()

        response = client.get(f"/images/{img_id}/export", params={"format": "jpeg"})

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"

    def test_export_default_format_is_png(self, client, mock_creative_director):
        img_id = uuid4()
        mock_creative_director.export_image.return_value = _create_test_png_bytes()

        response = client.get(f"/images/{img_id}/export")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

    def test_not_found_returns_404(self, client, mock_creative_director):
        mock_creative_director.export_image.side_effect = FileNotFoundError("not found")

        response = client.get(f"/images/{uuid4()}/export")
        assert response.status_code == 404

    def test_not_approved_returns_400(self, client, mock_creative_director):
        mock_creative_director.export_image.side_effect = ValueError("Only approved images")

        response = client.get(f"/images/{uuid4()}/export")
        assert response.status_code == 400
