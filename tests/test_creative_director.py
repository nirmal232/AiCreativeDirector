"""Tests for the CreativeDirector service.

Covers:
- _get_app lazy initialisation (16.1)
- submit_product workflow invocation and result building (16.2)
- get_workflow_status checkpointer retrieval (16.3)
- resume_workflow checkpoint recovery and force restart (16.4)
- export_image approval check and format conversion (16.5)
- Helper methods: _determine_status, _calculate_progress, _get_current_agent, _convert_format
"""

from __future__ import annotations

import io
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from PIL import Image

from src.models.domain import EvaluatedImage, GeneratedImage, Product, WorkflowResult
from src.services.creative_director import CreativeDirector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_session():
    """Create a mock AsyncSession."""
    session = AsyncMock()
    session.add = MagicMock()
    return session


def _make_product() -> Product:
    return Product(id=uuid4(), image=b"\x89PNG", name="Widget")


def _make_generated_image() -> GeneratedImage:
    return GeneratedImage(id=uuid4(), data=b"\x89PNG", metadata={"provider": "huggingface"})


def _make_evaluated_image(score: int = 80) -> EvaluatedImage:
    return EvaluatedImage(
        id=uuid4(),
        image=_make_generated_image(),
        evaluation={"score": score, "approved": score >= 70},
        workflow_id=uuid4(),
        product_id=uuid4(),
    )


def _make_final_state(
    evaluated_images=None,
    generation_errors=None,
    errors=None,
    current_stage="completed",
):
    """Build a dict resembling the final LangGraph state."""
    return {
        "product": _make_product(),
        "brand_id": "brand-1",
        "workflow_id": "wf-1",
        "current_stage": current_stage,
        "compositions": [],
        "generated_images": [],
        "generation_errors": generation_errors or [],
        "evaluated_images": evaluated_images or [],
        "errors": errors or [],
    }


def _create_test_png_bytes() -> bytes:
    """Create a minimal valid PNG image in memory."""
    img = Image.new("RGBA", (2, 2), color=(255, 0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ===========================================================================
# 16.1 – _get_app lazy initialisation
# ===========================================================================


class TestGetApp:
    """Tests for CreativeDirector._get_app."""

    @pytest.mark.asyncio
    async def test_creates_app_on_first_call(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_app = AsyncMock()
        with patch(
            "src.services.creative_director.create_workflow",
            return_value=mock_app,
        ) as mock_create, patch(
            "src.services.creative_director.get_settings",
        ):
            app = await director._get_app()
            assert app is mock_app
            mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_caches_app_on_subsequent_calls(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_app = AsyncMock()
        with patch(
            "src.services.creative_director.create_workflow",
            return_value=mock_app,
        ) as mock_create, patch(
            "src.services.creative_director.get_settings",
        ):
            app1 = await director._get_app()
            app2 = await director._get_app()
            assert app1 is app2
            # create_workflow should only be called once
            assert mock_create.await_count == 1

    @pytest.mark.asyncio
    async def test_passes_database_url_from_settings(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_settings = MagicMock()
        mock_settings.database_url = "postgresql+asyncpg://user:pass@localhost/test"

        with patch(
            "src.services.creative_director.create_workflow",
            return_value=AsyncMock(),
        ) as mock_create, patch(
            "src.services.creative_director.get_settings",
            return_value=mock_settings,
        ):
            await director._get_app()
            call_kwargs = mock_create.call_args
            assert call_kwargs.kwargs.get("database_url") == mock_settings.database_url

    @pytest.mark.asyncio
    async def test_handles_settings_error_gracefully(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        with patch(
            "src.services.creative_director.create_workflow",
            return_value=AsyncMock(),
        ) as mock_create, patch(
            "src.services.creative_director.get_settings",
            side_effect=Exception("no env"),
        ):
            await director._get_app()
            call_kwargs = mock_create.call_args
            assert call_kwargs.kwargs.get("database_url") is None


# ===========================================================================
# 16.2 – submit_product
# ===========================================================================


class TestSubmitProduct:
    """Tests for CreativeDirector.submit_product."""

    @pytest.mark.asyncio
    async def test_returns_workflow_result(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        evaluated = [_make_evaluated_image(90), _make_evaluated_image(70)]
        final_state = _make_final_state(evaluated_images=evaluated)

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.submit_product(_make_product(), "brand-1")

        assert isinstance(result, WorkflowResult)
        assert result.status == "completed"
        assert len(result.images) == 2

    @pytest.mark.asyncio
    async def test_images_sorted_by_score_descending(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        evaluated = [
            _make_evaluated_image(50),
            _make_evaluated_image(95),
            _make_evaluated_image(72),
        ]
        final_state = _make_final_state(evaluated_images=evaluated)

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.submit_product(_make_product(), "brand-1")

        scores = [img.get("score", 0) for img in result.images]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_errors_propagated(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        errors = [{"stage": "generation", "message": "timeout"}]
        final_state = _make_final_state(errors=errors)

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.submit_product(_make_product(), "brand-1")
        assert len(result.errors) == 1
        assert result.errors[0]["stage"] == "generation"

    @pytest.mark.asyncio
    async def test_invokes_app_with_correct_config(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = _make_final_state()
        director._app = mock_app

        await director.submit_product(_make_product(), "brand-1")

        call_args = mock_app.ainvoke.call_args
        initial_state = call_args[0][0]
        config = call_args[0][1]

        assert "product" in initial_state
        assert initial_state["brand_id"] == "brand-1"
        assert "configurable" in config
        assert "thread_id" in config["configurable"]

    @pytest.mark.asyncio
    async def test_partial_failure_status(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        final_state = _make_final_state(
            evaluated_images=[_make_evaluated_image(80)],
            generation_errors=[{"provider": "huggingface", "message": "err"}],
        )

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.submit_product(_make_product(), "brand-1")
        assert result.status == "partial_failure"

    @pytest.mark.asyncio
    async def test_failed_status(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        final_state = _make_final_state(current_stage="failed")

        mock_app = AsyncMock()
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.submit_product(_make_product(), "brand-1")
        assert result.status == "failed"


# ===========================================================================
# 16.3 – get_workflow_status
# ===========================================================================


class TestGetWorkflowStatus:
    """Tests for CreativeDirector.get_workflow_status."""

    @pytest.mark.asyncio
    async def test_returns_status_for_existing_workflow(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_state = SimpleNamespace(
            values={"current_stage": "generation"},
            created_at=datetime(2024, 1, 1),
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        director._app = mock_app

        status = await director.get_workflow_status("wf-123")

        assert status is not None
        assert status.workflow_id == "wf-123"
        assert status.stage == "generation"
        assert status.progress == 50
        assert status.current_agent == "ImageGenerator"

    @pytest.mark.asyncio
    async def test_returns_none_when_state_is_none(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_app = AsyncMock()
        mock_app.aget_state.return_value = None
        director._app = mock_app

        status = await director.get_workflow_status("nonexistent")
        assert status is None

    @pytest.mark.asyncio
    async def test_returns_none_when_values_empty(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_state = SimpleNamespace(values={}, created_at=datetime(2024, 1, 1))
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        director._app = mock_app

        status = await director.get_workflow_status("wf-empty")
        assert status is None

    @pytest.mark.asyncio
    async def test_progress_for_analysis_stage(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_state = SimpleNamespace(
            values={"current_stage": "analysis"},
            created_at=datetime(2024, 1, 1),
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        director._app = mock_app

        status = await director.get_workflow_status("wf-1")
        assert status.progress == 25
        assert status.current_agent == "CompositionAnalyst"

    @pytest.mark.asyncio
    async def test_progress_for_completed_stage(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_state = SimpleNamespace(
            values={"current_stage": "completed"},
            created_at=datetime(2024, 1, 1),
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        director._app = mock_app

        status = await director.get_workflow_status("wf-done")
        assert status.progress == 100
        assert status.current_agent == "None"


# ===========================================================================
# 16.4 – resume_workflow
# ===========================================================================


class TestResumeWorkflow:
    """Tests for CreativeDirector.resume_workflow."""

    @pytest.mark.asyncio
    async def test_raises_when_workflow_not_found(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_app = AsyncMock()
        mock_app.aget_state.return_value = None
        director._app = mock_app

        with pytest.raises(FileNotFoundError, match="not found"):
            await director.resume_workflow("nonexistent")

    @pytest.mark.asyncio
    async def test_raises_when_state_values_empty(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_state = SimpleNamespace(values={}, created_at=datetime(2024, 1, 1))
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        director._app = mock_app

        with pytest.raises(FileNotFoundError, match="not found"):
            await director.resume_workflow("wf-empty")

    @pytest.mark.asyncio
    async def test_resumes_from_checkpoint(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        final_state = _make_final_state(
            evaluated_images=[_make_evaluated_image(85)],
        )

        mock_state = SimpleNamespace(
            values={"product": _make_product(), "brand_id": "b1", "current_stage": "evaluation"},
            created_at=datetime(2024, 1, 1),
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        mock_app.ainvoke.return_value = final_state
        director._app = mock_app

        result = await director.resume_workflow("wf-resume")

        assert isinstance(result, WorkflowResult)
        assert result.workflow_id == "wf-resume"
        # ainvoke called with None (resume from checkpoint)
        mock_app.ainvoke.assert_awaited_once()
        call_args = mock_app.ainvoke.call_args[0]
        assert call_args[0] is None

    @pytest.mark.asyncio
    async def test_force_restart_calls_submit_product(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        product = _make_product()
        mock_state = SimpleNamespace(
            values={"product": product, "brand_id": "b1", "current_stage": "failed"},
            created_at=datetime(2024, 1, 1),
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = mock_state
        mock_app.ainvoke.return_value = _make_final_state()
        director._app = mock_app

        result = await director.resume_workflow("wf-restart", force_restart=True)

        assert isinstance(result, WorkflowResult)
        # ainvoke should be called with a full initial state (not None)
        call_args = mock_app.ainvoke.call_args[0]
        assert call_args[0] is not None
        assert "product" in call_args[0]


# ===========================================================================
# 16.5 – export_image
# ===========================================================================


class TestExportImage:
    """Tests for CreativeDirector.export_image."""

    @pytest.mark.asyncio
    async def test_raises_when_image_not_found(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = None

        with pytest.raises(FileNotFoundError, match="not found"):
            await director.export_image(str(uuid4()), "png")

    @pytest.mark.asyncio
    async def test_raises_when_image_not_approved(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_record = MagicMock()
        mock_record.evaluation = {"score": 50, "approved": False}
        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = mock_record

        with pytest.raises(ValueError, match="approved"):
            await director.export_image(str(uuid4()), "png")

    @pytest.mark.asyncio
    async def test_raises_when_evaluation_missing(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        mock_record = MagicMock()
        mock_record.evaluation = None
        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = mock_record

        with pytest.raises(ValueError, match="approved"):
            await director.export_image(str(uuid4()), "png")

    @pytest.mark.asyncio
    async def test_exports_approved_image_as_png(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        png_bytes = _create_test_png_bytes()

        mock_record = MagicMock()
        mock_record.evaluation = {"score": 85, "approved": True}
        mock_record.storage_path = "/images/test.png"
        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = mock_record

        with patch(
            "src.services.creative_director.get_storage_config",
            return_value={"type": "local", "local_path": "/tmp"},
        ), patch(
            "src.services.creative_director.ImageStorage"
        ) as MockStorage:
            mock_storage_instance = AsyncMock()
            mock_storage_instance.retrieve.return_value = png_bytes
            MockStorage.return_value = mock_storage_instance

            result = await director.export_image(str(uuid4()), "png")

        assert isinstance(result, bytes)
        assert len(result) > 0
        # Verify it's valid PNG by opening with Pillow
        img = Image.open(io.BytesIO(result))
        assert img.format == "PNG"

    @pytest.mark.asyncio
    async def test_exports_approved_image_as_jpeg(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        png_bytes = _create_test_png_bytes()

        mock_record = MagicMock()
        mock_record.evaluation = {"score": 75, "approved": True}
        mock_record.storage_path = "/images/test.png"
        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = mock_record

        with patch(
            "src.services.creative_director.get_storage_config",
            return_value={"type": "local", "local_path": "/tmp"},
        ), patch(
            "src.services.creative_director.ImageStorage"
        ) as MockStorage:
            mock_storage_instance = AsyncMock()
            mock_storage_instance.retrieve.return_value = png_bytes
            MockStorage.return_value = mock_storage_instance

            result = await director.export_image(str(uuid4()), "jpeg")

        img = Image.open(io.BytesIO(result))
        assert img.format == "JPEG"

    @pytest.mark.asyncio
    async def test_exports_approved_image_as_webp(self):
        session = _make_mock_session()
        director = CreativeDirector(session)

        png_bytes = _create_test_png_bytes()

        mock_record = MagicMock()
        mock_record.evaluation = {"score": 90, "approved": True}
        mock_record.storage_path = "/images/test.png"
        director.image_repository = AsyncMock()
        director.image_repository.find_by_id.return_value = mock_record

        with patch(
            "src.services.creative_director.get_storage_config",
            return_value={"type": "local", "local_path": "/tmp"},
        ), patch(
            "src.services.creative_director.ImageStorage"
        ) as MockStorage:
            mock_storage_instance = AsyncMock()
            mock_storage_instance.retrieve.return_value = png_bytes
            MockStorage.return_value = mock_storage_instance

            result = await director.export_image(str(uuid4()), "webp")

        img = Image.open(io.BytesIO(result))
        assert img.format == "WEBP"


# ===========================================================================
# Helper methods
# ===========================================================================


class TestDetermineStatus:
    """Tests for CreativeDirector._determine_status."""

    def test_completed_when_no_errors(self):
        state = _make_final_state(current_stage="completed")
        assert CreativeDirector._determine_status(state) == "completed"

    def test_failed_when_stage_is_failed(self):
        state = _make_final_state(current_stage="failed")
        assert CreativeDirector._determine_status(state) == "failed"

    def test_partial_failure_with_errors_and_images(self):
        state = _make_final_state(
            evaluated_images=[_make_evaluated_image()],
            generation_errors=[{"provider": "huggingface", "message": "err"}],
        )
        assert CreativeDirector._determine_status(state) == "partial_failure"

    def test_completed_with_images_no_errors(self):
        state = _make_final_state(
            evaluated_images=[_make_evaluated_image()],
            generation_errors=[],
        )
        assert CreativeDirector._determine_status(state) == "completed"


class TestCalculateProgress:
    """Tests for CreativeDirector._calculate_progress."""

    def test_analysis_is_25(self):
        assert CreativeDirector._calculate_progress("analysis") == 25

    def test_generation_is_50(self):
        assert CreativeDirector._calculate_progress("generation") == 50

    def test_evaluation_is_75(self):
        assert CreativeDirector._calculate_progress("evaluation") == 75

    def test_completed_is_100(self):
        assert CreativeDirector._calculate_progress("completed") == 100

    def test_failed_is_0(self):
        assert CreativeDirector._calculate_progress("failed") == 0

    def test_unknown_stage_is_0(self):
        assert CreativeDirector._calculate_progress("unknown") == 0

    def test_none_stage_is_0(self):
        assert CreativeDirector._calculate_progress(None) == 0


class TestGetCurrentAgent:
    """Tests for CreativeDirector._get_current_agent."""

    def test_analysis_maps_to_composition_analyst(self):
        assert CreativeDirector._get_current_agent("analysis") == "CompositionAnalyst"

    def test_generation_maps_to_image_generator(self):
        assert CreativeDirector._get_current_agent("generation") == "ImageGenerator"

    def test_evaluation_maps_to_brand_evaluator(self):
        assert CreativeDirector._get_current_agent("evaluation") == "BrandEvaluator"

    def test_completed_maps_to_none(self):
        assert CreativeDirector._get_current_agent("completed") == "None"

    def test_failed_maps_to_none(self):
        assert CreativeDirector._get_current_agent("failed") == "None"

    def test_unknown_stage_maps_to_unknown(self):
        assert CreativeDirector._get_current_agent("bogus") == "Unknown"

    def test_none_stage_maps_to_unknown(self):
        assert CreativeDirector._get_current_agent(None) == "Unknown"


class TestConvertFormat:
    """Tests for CreativeDirector._convert_format."""

    @pytest.mark.asyncio
    async def test_convert_to_png(self):
        png_bytes = _create_test_png_bytes()
        result = await CreativeDirector._convert_format(png_bytes, "png")
        img = Image.open(io.BytesIO(result))
        assert img.format == "PNG"

    @pytest.mark.asyncio
    async def test_convert_to_jpeg(self):
        png_bytes = _create_test_png_bytes()
        result = await CreativeDirector._convert_format(png_bytes, "jpeg")
        img = Image.open(io.BytesIO(result))
        assert img.format == "JPEG"

    @pytest.mark.asyncio
    async def test_convert_to_webp(self):
        png_bytes = _create_test_png_bytes()
        result = await CreativeDirector._convert_format(png_bytes, "webp")
        img = Image.open(io.BytesIO(result))
        assert img.format == "WEBP"

    @pytest.mark.asyncio
    async def test_unsupported_format_raises(self):
        png_bytes = _create_test_png_bytes()
        with pytest.raises(ValueError, match="Unsupported"):
            await CreativeDirector._convert_format(png_bytes, "bmp")

    @pytest.mark.asyncio
    async def test_rgba_to_jpeg_converts_to_rgb(self):
        """RGBA images should be converted to RGB for JPEG export."""
        img = Image.new("RGBA", (2, 2), color=(255, 0, 0, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        rgba_png = buf.getvalue()

        result = await CreativeDirector._convert_format(rgba_png, "jpeg")
        out_img = Image.open(io.BytesIO(result))
        assert out_img.format == "JPEG"
        assert out_img.mode == "RGB"
