"""Tests for checkpoint recovery helpers.

Covers:
- determine_recovery_stage() – maps existing state data to the correct stage
- prepare_recovery_state() – builds a clean state for resumption
- resume_workflow() – orchestrates checkpoint retrieval and re-invocation
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.models.domain import Composition, EvaluatedImage, GeneratedImage, Product
from src.services.checkpoint_recovery import (
    RECOVERY_NODE_MAP,
    determine_recovery_stage,
    prepare_recovery_state,
    resume_workflow,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_product() -> Product:
    return Product(id=uuid4(), image=b"\x89PNG", name="Widget")


def _make_composition() -> Composition:
    return Composition(
        id=uuid4(),
        camera_angle="eye-level",
        lighting_style="natural",
        background={"type": "solid", "color": "#fff"},
        prop_suggestions=["plant"],
        style_notes="minimal",
    )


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


def _base_state(**overrides) -> dict:
    """Build a minimal workflow state dict with optional overrides."""
    state = {
        "product": _make_product(),
        "brand_id": "brand-1",
        "workflow_id": "wf-1",
        "current_stage": "failed",
        "compositions": [],
        "generated_images": [],
        "generation_errors": [],
        "evaluated_images": [],
        "errors": [{"stage": "generation", "message": "timeout"}],
    }
    state.update(overrides)
    return state


# ===========================================================================
# determine_recovery_stage
# ===========================================================================


class TestDetermineRecoveryStage:
    """Tests for determine_recovery_stage()."""

    def test_returns_analysis_when_state_is_empty(self):
        state = _base_state()
        assert determine_recovery_stage(state) == "analysis"

    def test_returns_generation_when_compositions_exist(self):
        state = _base_state(compositions=[_make_composition()])
        assert determine_recovery_stage(state) == "generation"

    def test_returns_evaluation_when_generated_images_exist(self):
        state = _base_state(
            compositions=[_make_composition()],
            generated_images=[_make_generated_image()],
        )
        assert determine_recovery_stage(state) == "evaluation"

    def test_returns_completed_when_evaluated_images_exist(self):
        state = _base_state(
            compositions=[_make_composition()],
            generated_images=[_make_generated_image()],
            evaluated_images=[_make_evaluated_image()],
        )
        assert determine_recovery_stage(state) == "completed"

    def test_evaluated_images_takes_priority_over_generated(self):
        """Even if generated_images exist, evaluated_images wins."""
        state = _base_state(
            generated_images=[_make_generated_image()],
            evaluated_images=[_make_evaluated_image()],
        )
        assert determine_recovery_stage(state) == "completed"

    def test_generated_images_takes_priority_over_compositions(self):
        state = _base_state(
            compositions=[_make_composition()],
            generated_images=[_make_generated_image()],
        )
        assert determine_recovery_stage(state) == "evaluation"

    def test_empty_lists_treated_as_absent(self):
        state = _base_state(
            compositions=[],
            generated_images=[],
            evaluated_images=[],
        )
        assert determine_recovery_stage(state) == "analysis"


# ===========================================================================
# prepare_recovery_state
# ===========================================================================


class TestPrepareRecoveryState:
    """Tests for prepare_recovery_state()."""

    def test_clears_errors(self):
        state = _base_state(errors=[{"msg": "boom"}])
        recovery = prepare_recovery_state(state)
        assert recovery["errors"] == []

    def test_sets_current_stage_to_recovery_point(self):
        state = _base_state(compositions=[_make_composition()])
        recovery = prepare_recovery_state(state)
        assert recovery["current_stage"] == "generation"

    def test_preserves_existing_data(self):
        comp = _make_composition()
        state = _base_state(compositions=[comp], brand_id="brand-42")
        recovery = prepare_recovery_state(state)
        assert recovery["compositions"] == [comp]
        assert recovery["brand_id"] == "brand-42"

    def test_does_not_mutate_original_state(self):
        state = _base_state(errors=[{"msg": "err"}])
        original_errors = state["errors"].copy()
        prepare_recovery_state(state)
        assert state["errors"] == original_errors
        assert state["current_stage"] == "failed"

    def test_analysis_stage_when_no_data(self):
        state = _base_state()
        recovery = prepare_recovery_state(state)
        assert recovery["current_stage"] == "analysis"

    def test_evaluation_stage_when_images_generated(self):
        state = _base_state(generated_images=[_make_generated_image()])
        recovery = prepare_recovery_state(state)
        assert recovery["current_stage"] == "evaluation"

    def test_completed_stage_when_images_evaluated(self):
        state = _base_state(evaluated_images=[_make_evaluated_image()])
        recovery = prepare_recovery_state(state)
        assert recovery["current_stage"] == "completed"


# ===========================================================================
# resume_workflow
# ===========================================================================


class TestResumeWorkflow:
    """Tests for the resume_workflow() async helper."""

    @pytest.mark.asyncio
    async def test_raises_when_no_checkpoint(self):
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = None

        with pytest.raises(FileNotFoundError, match="not found"):
            await resume_workflow(mock_app, "nonexistent")

    @pytest.mark.asyncio
    async def test_raises_when_values_empty(self):
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = SimpleNamespace(values={})

        with pytest.raises(FileNotFoundError, match="not found"):
            await resume_workflow(mock_app, "wf-empty")

    @pytest.mark.asyncio
    async def test_invokes_with_recovery_state_when_failed(self):
        state_values = _base_state(
            current_stage="failed",
            compositions=[_make_composition()],
        )
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = SimpleNamespace(values=state_values)
        mock_app.ainvoke.return_value = {"current_stage": "completed"}

        result = await resume_workflow(mock_app, "wf-failed")

        # Should have been called with a recovery state (not None)
        call_args = mock_app.ainvoke.call_args[0]
        recovery_state = call_args[0]
        assert recovery_state is not None
        assert recovery_state["current_stage"] == "generation"
        assert recovery_state["errors"] == []
        assert result == {"current_stage": "completed"}

    @pytest.mark.asyncio
    async def test_invokes_with_none_when_not_failed(self):
        state_values = _base_state(current_stage="evaluation")
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = SimpleNamespace(values=state_values)
        mock_app.ainvoke.return_value = {"current_stage": "completed"}

        result = await resume_workflow(mock_app, "wf-running")

        call_args = mock_app.ainvoke.call_args[0]
        assert call_args[0] is None
        assert result == {"current_stage": "completed"}

    @pytest.mark.asyncio
    async def test_passes_correct_config(self):
        state_values = _base_state(current_stage="evaluation")
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = SimpleNamespace(values=state_values)
        mock_app.ainvoke.return_value = {}

        await resume_workflow(mock_app, "wf-cfg")

        config = mock_app.ainvoke.call_args[0][1]
        assert config == {"configurable": {"thread_id": "wf-cfg"}}

    @pytest.mark.asyncio
    async def test_recovery_from_failed_with_no_data_restarts_analysis(self):
        """A failed workflow with no intermediate data restarts from analysis."""
        state_values = _base_state(current_stage="failed")
        mock_app = AsyncMock()
        mock_app.aget_state.return_value = SimpleNamespace(values=state_values)
        mock_app.ainvoke.return_value = {"current_stage": "completed"}

        await resume_workflow(mock_app, "wf-restart")

        recovery_state = mock_app.ainvoke.call_args[0][0]
        assert recovery_state["current_stage"] == "analysis"


# ===========================================================================
# RECOVERY_NODE_MAP
# ===========================================================================


class TestRecoveryNodeMap:
    """Verify the RECOVERY_NODE_MAP constant is correct."""

    def test_completed_maps_to_finalize(self):
        assert RECOVERY_NODE_MAP["completed"] == "finalize_results"

    def test_evaluation_maps_to_brand_evaluator(self):
        assert RECOVERY_NODE_MAP["evaluation"] == "brand_evaluator"

    def test_generation_maps_to_image_generator(self):
        assert RECOVERY_NODE_MAP["generation"] == "image_generator"

    def test_analysis_maps_to_composition_analyst(self):
        assert RECOVERY_NODE_MAP["analysis"] == "composition_analyst"
