"""Tests for the Brand Evaluator agent node.

Covers:
- brand_evaluator_node: guidelines retrieval, evaluator setup, error handling,
  evaluation loop, scoring, approval logic, feedback parsing
- build_evaluator_client: configuration
- _build_evaluation_prompt: prompt construction
- _parse_evaluation_response: JSON parsing
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from src.agents.brand_evaluator import (
    APPROVAL_THRESHOLD,
    _build_evaluation_prompt,
    _parse_evaluation_response,
    brand_evaluator_node,
    build_evaluator_client,
)
from src.agents.state import CreativeDirectorState
from src.models.domain import GeneratedImage, Product


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_state(**overrides) -> CreativeDirectorState:
    base: CreativeDirectorState = {
        "product": Product(id=uuid4(), image=b"img", name="Test"),
        "brand_id": "brand-123",
        "product_attributes": None,
        "compositions": [],
        "generated_images": [],
        "generation_errors": [],
        "evaluated_images": [],
        "workflow_id": "wf-1",
        "current_stage": "evaluation",
        "errors": [],
        "brand_assets": None,
        "brand_guidelines": None,
    }
    base.update(overrides)
    return base


def _sample_guidelines() -> dict:
    return {
        "color_rules": [{"primary": "#FF0000"}],
        "visual_styles": ["minimalist", "modern"],
        "imagery_standards": ["high-resolution", "clean-background"],
        "prohibited_elements": ["text-overlay", "watermark"],
    }


def _sample_generated_image() -> GeneratedImage:
    return GeneratedImage(
        id=uuid4(),
        data=b"\x89PNG\r\n\x1a\n" + b"\x00" * 100,
        metadata={"provider": "huggingface", "prompt_used": "test prompt"},
    )


def _mock_evaluation_response(score: int = 85, overall_notes: str = "Good") -> str:
    return json.dumps({
        "score": score,
        "feedback": {
            "color_accuracy": {"score": score, "issues": [], "suggestions": []},
            "composition_alignment": {"score": score - 5, "issues": [], "suggestions": []},
            "style_consistency": {"score": score + 3, "issues": [], "suggestions": []},
        },
        "overall_notes": overall_notes,
    })


# ===========================================================================
# build_evaluator_client
# ===========================================================================


class TestBuildEvaluatorClient:
    """Tests for the build_evaluator_client helper."""

    def test_returns_inference_client(self):
        client = build_evaluator_client(api_token="test-key")
        assert client is not None

    @patch.dict("os.environ", {"HF_API_TOKEN": "env-token"})
    def test_uses_env_token_by_default(self):
        client = build_evaluator_client()
        assert client is not None


# ===========================================================================
# brand_evaluator_node
# ===========================================================================


class TestBrandEvaluatorNode:
    """Tests for the brand_evaluator_node LangGraph node function."""

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_retrieves_guidelines_via_mcp(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_build_client.return_value = MagicMock()

        state = _minimal_state()
        result = await brand_evaluator_node(state)

        mock_instance.get_brand_guidelines.assert_awaited_once_with("brand-123")
        assert result["brand_guidelines"] == _sample_guidelines()

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_reuses_guidelines_from_state(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_mcp_cls.return_value = mock_instance

        mock_build_client.return_value = MagicMock()

        existing_guidelines = _sample_guidelines()
        state = _minimal_state(brand_guidelines=existing_guidelines)
        result = await brand_evaluator_node(state)

        mock_instance.get_brand_guidelines.assert_not_awaited()
        assert result["brand_guidelines"] == existing_guidelines

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_returns_completed_stage(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_build_client.return_value = MagicMock()

        state = _minimal_state()
        result = await brand_evaluator_node(state)

        assert result["current_stage"] == "completed"

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_returns_empty_evaluated_images_when_no_generated(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_build_client.return_value = MagicMock()

        state = _minimal_state(generated_images=[])
        result = await brand_evaluator_node(state)

        assert result["evaluated_images"] == []

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_fails_on_mcp_error(self, mock_mcp_cls):
        from src.services.mcp_connector import MCPConnectorError

        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.side_effect = MCPConnectorError("server down")
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state()
        result = await brand_evaluator_node(state)

        assert result["current_stage"] == "failed"
        assert len(result["errors"]) == 1
        assert result["errors"][0]["agent"] == "BrandEvaluator"
        assert result["errors"][0]["recoverable"] is False

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_configures_evaluator_client(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_build_client.return_value = mock_client

        state = _minimal_state()
        await brand_evaluator_node(state)

        mock_build_client.assert_called_once()

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_guidelines_returned_in_state(self, mock_mcp_cls, mock_build_client):
        guidelines = _sample_guidelines()
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = guidelines
        mock_mcp_cls.return_value = mock_instance

        mock_build_client.return_value = MagicMock()

        state = _minimal_state()
        result = await brand_evaluator_node(state)

        assert "brand_guidelines" in result
        assert result["brand_guidelines"]["color_rules"] == [{"primary": "#FF0000"}]


# ===========================================================================
# _build_evaluation_prompt
# ===========================================================================


class TestBuildEvaluationPrompt:

    def test_includes_color_rules(self):
        prompt = _build_evaluation_prompt(_sample_guidelines())
        assert "#FF0000" in prompt

    def test_includes_prohibited_elements(self):
        prompt = _build_evaluation_prompt(_sample_guidelines())
        assert "text-overlay" in prompt
        assert "watermark" in prompt

    def test_includes_visual_styles(self):
        prompt = _build_evaluation_prompt(_sample_guidelines())
        assert "minimalist" in prompt

    def test_handles_empty_guidelines(self):
        prompt = _build_evaluation_prompt({})
        assert "score" in prompt.lower()


# ===========================================================================
# _parse_evaluation_response
# ===========================================================================


class TestParseEvaluationResponse:

    def test_parses_plain_json(self):
        result = _parse_evaluation_response('{"score": 80, "feedback": {}}')
        assert result["score"] == 80

    def test_strips_markdown_fences(self):
        result = _parse_evaluation_response('```json\n{"score": 75}\n```')
        assert result["score"] == 75

    def test_raises_on_invalid_json(self):
        with pytest.raises(Exception):
            _parse_evaluation_response("not json")


# ===========================================================================
# Evaluation Loop Tests
# ===========================================================================


class TestEvaluationLoop:

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_evaluates_single_image_approved(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=85)
        mock_build_client.return_value = mock_client

        img = _sample_generated_image()
        state = _minimal_state(generated_images=[img])
        result = await brand_evaluator_node(state)

        assert len(result["evaluated_images"]) == 1
        ev = result["evaluated_images"][0]
        assert ev.evaluation["score"] == 85
        assert ev.evaluation["approved"] is True

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_evaluates_single_image_not_approved(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=50, overall_notes="Colors off")
        mock_build_client.return_value = mock_client

        img = _sample_generated_image()
        state = _minimal_state(generated_images=[img])
        result = await brand_evaluator_node(state)

        ev = result["evaluated_images"][0]
        assert ev.evaluation["score"] == 50
        assert ev.evaluation["approved"] is False
        notes = ev.evaluation["feedback"]["overall_notes"]
        assert "50" in notes

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_evaluates_multiple_images(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.side_effect = [
            _mock_evaluation_response(score=90),
            _mock_evaluation_response(score=40),
            _mock_evaluation_response(score=70),
        ]
        mock_build_client.return_value = mock_client

        images = [_sample_generated_image() for _ in range(3)]
        state = _minimal_state(generated_images=images)
        result = await brand_evaluator_node(state)

        assert len(result["evaluated_images"]) == 3
        scores = [e.evaluation["score"] for e in result["evaluated_images"]]
        assert scores == [90, 40, 70]

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_threshold_boundary_exactly_70(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=70)
        mock_build_client.return_value = mock_client

        state = _minimal_state(generated_images=[_sample_generated_image()])
        result = await brand_evaluator_node(state)
        assert result["evaluated_images"][0].evaluation["approved"] is True

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_handles_json_parse_error_gracefully(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = "This is not valid JSON"
        mock_build_client.return_value = mock_client

        state = _minimal_state(generated_images=[_sample_generated_image()])
        result = await brand_evaluator_node(state)

        ev = result["evaluated_images"][0]
        assert ev.evaluation["score"] == 0
        assert ev.evaluation["approved"] is False
        assert "Evaluation failed" in ev.evaluation["feedback"]["overall_notes"]

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_feedback_structure(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=80)
        mock_build_client.return_value = mock_client

        state = _minimal_state(generated_images=[_sample_generated_image()])
        result = await brand_evaluator_node(state)

        feedback = result["evaluated_images"][0].evaluation["feedback"]
        assert "color_accuracy" in feedback
        assert "composition_alignment" in feedback
        assert "style_consistency" in feedback
        assert "overall_notes" in feedback

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_evaluated_image_has_correct_ids(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=80)
        mock_build_client.return_value = mock_client

        product = Product(id=uuid4(), image=b"img", name="Test")
        state = _minimal_state(
            product=product,
            workflow_id="wf-42",
            generated_images=[_sample_generated_image()],
        )
        result = await brand_evaluator_node(state)

        ev = result["evaluated_images"][0]
        assert ev.workflow_id == "wf-42"
        assert ev.product_id == product.id

    @pytest.mark.asyncio
    @patch("src.agents.brand_evaluator.build_evaluator_client")
    @patch("src.agents.brand_evaluator.MCPConnector")
    async def test_client_called_per_image(self, mock_mcp_cls, mock_build_client):
        mock_instance = AsyncMock()
        mock_instance.get_brand_guidelines.return_value = _sample_guidelines()
        mock_mcp_cls.return_value = mock_instance

        mock_client = MagicMock()
        mock_client.text_generation.return_value = _mock_evaluation_response(score=80)
        mock_build_client.return_value = mock_client

        images = [_sample_generated_image() for _ in range(4)]
        state = _minimal_state(generated_images=images)
        await brand_evaluator_node(state)

        assert mock_client.text_generation.call_count == 4
