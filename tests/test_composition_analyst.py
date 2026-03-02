"""Tests for the Composition Analyst agent node.

Covers:
- validate_image_quality: valid images, invalid bytes, undersized images, empty bytes
- composition_analyst_node: brand asset retrieval, image validation, error handling
- LangChain chain integration: CompositionOutput parsing, Composition domain conversion
"""

import io
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from PIL import Image

from src.agents.composition_analyst import (
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
    CompositionOutput,
    CompositionSuggestion,
    build_composition_chain,
    composition_analyst_node,
    validate_image_quality,
)
from src.agents.state import CreativeDirectorState
from src.models.domain import Composition, Product


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png(width: int = 200, height: int = 200) -> bytes:
    """Create a minimal valid PNG image of the given dimensions."""
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _minimal_state(**overrides) -> CreativeDirectorState:
    """Return a minimal valid state dict with optional overrides."""
    base: CreativeDirectorState = {
        "product": Product(id=uuid4(), image=_make_png(), name="Test Product"),
        "brand_id": "brand-123",
        "product_attributes": None,
        "compositions": [],
        "generated_images": [],
        "generation_errors": [],
        "evaluated_images": [],
        "workflow_id": "wf-1",
        "current_stage": "analysis",
        "errors": [],
        "brand_assets": None,
        "brand_guidelines": None,
    }
    base.update(overrides)  # type: ignore[arg-type]
    return base


def _sample_composition_output() -> CompositionOutput:
    """Return a sample CompositionOutput for mocking the chain result."""
    return CompositionOutput(
        product_attributes={
            "category": "electronics",
            "color_palette": ["#000000", "#FFFFFF"],
            "dimensions": {"width": 20, "height": 15, "depth": 5},
            "key_features": ["wireless", "noise-canceling"],
        },
        compositions=[
            CompositionSuggestion(
                camera_angle="eye-level",
                lighting_style="studio",
                background={"type": "solid", "color": "#F5F5F5", "description": "Clean white studio"},
                prop_suggestions=["wooden table", "plant"],
                style_notes="Minimalist product shot",
            ),
            CompositionSuggestion(
                camera_angle="high-angle",
                lighting_style="natural",
                background={"type": "gradient", "description": "Warm sunset gradient"},
                prop_suggestions=["fabric", "coffee cup"],
                style_notes="Lifestyle context shot",
            ),
            CompositionSuggestion(
                camera_angle="close-up",
                lighting_style="dramatic",
                background={"type": "dark", "color": "#1A1A1A", "description": "Dark moody backdrop"},
                prop_suggestions=[],
                style_notes="Detail-focused dramatic shot",
            ),
        ],
    )


def _brand_assets_with_palette() -> dict:
    """Return sample brand assets with color palette and reference images."""
    return {
        "color_palette": {"primary": ["#FF0000", "#0000FF"]},
        "logos": [],
        "reference_images": [
            {"style": "minimalist"},
            {"style": "modern"},
        ],
    }


# ===========================================================================
# validate_image_quality
# ===========================================================================


class TestValidateImageQuality:
    """Tests for the validate_image_quality helper function."""

    @pytest.mark.asyncio
    async def test_valid_png_passes(self):
        result = await validate_image_quality(_make_png(200, 200))
        assert result == {"valid": True}

    @pytest.mark.asyncio
    async def test_valid_jpeg_passes(self):
        img = Image.new("RGB", (150, 150), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        result = await validate_image_quality(buf.getvalue())
        assert result == {"valid": True}

    @pytest.mark.asyncio
    async def test_exact_minimum_dimensions_passes(self):
        result = await validate_image_quality(
            _make_png(MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT)
        )
        assert result == {"valid": True}

    @pytest.mark.asyncio
    async def test_empty_bytes_fails(self):
        result = await validate_image_quality(b"")
        assert result["valid"] is False
        assert "empty" in result["reason"].lower()

    @pytest.mark.asyncio
    async def test_invalid_bytes_fails(self):
        result = await validate_image_quality(b"not-an-image")
        assert result["valid"] is False
        assert "not a valid image" in result["reason"].lower()

    @pytest.mark.asyncio
    async def test_undersized_width_fails(self):
        result = await validate_image_quality(_make_png(50, 200))
        assert result["valid"] is False
        assert "50x200" in result["reason"]
        assert str(MIN_IMAGE_WIDTH) in result["reason"]

    @pytest.mark.asyncio
    async def test_undersized_height_fails(self):
        result = await validate_image_quality(_make_png(200, 50))
        assert result["valid"] is False
        assert "200x50" in result["reason"]

    @pytest.mark.asyncio
    async def test_undersized_both_fails(self):
        result = await validate_image_quality(_make_png(10, 10))
        assert result["valid"] is False
        assert "10x10" in result["reason"]


# ===========================================================================
# CompositionOutput model
# ===========================================================================


class TestCompositionOutput:
    """Tests for the CompositionOutput Pydantic model."""

    def test_valid_output_parses(self):
        output = _sample_composition_output()
        assert len(output.compositions) == 3
        assert "category" in output.product_attributes

    def test_requires_at_least_3_compositions(self):
        with pytest.raises(Exception):
            CompositionOutput(
                product_attributes={"category": "test"},
                compositions=[
                    CompositionSuggestion(
                        camera_angle="eye-level",
                        lighting_style="studio",
                        background={"type": "solid", "description": "white"},
                    ),
                ],
            )

    def test_composition_suggestion_defaults(self):
        c = CompositionSuggestion(
            camera_angle="eye-level",
            lighting_style="natural",
            background={"type": "solid", "description": "white"},
        )
        assert c.prop_suggestions == []
        assert c.style_notes == ""


# ===========================================================================
# build_composition_chain
# ===========================================================================


class TestBuildCompositionChain:
    """Tests for the build_composition_chain factory."""

    def test_returns_chain_and_parser(self):
        chain, parser = build_composition_chain(api_token="test-key")
        assert chain is not None
        assert parser is not None

    def test_parser_has_format_instructions(self):
        _, parser = build_composition_chain(api_token="test-key")
        instructions = parser.get_format_instructions()
        assert "product_attributes" in instructions
        assert "compositions" in instructions


# ===========================================================================
# composition_analyst_node
# ===========================================================================


class TestCompositionAnalystNode:
    """Tests for the composition_analyst_node LangGraph node function."""

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_returns_compositions_on_success(self, mock_mcp_cls, mock_build_chain):
        """When MCP returns assets and chain succeeds, node returns compositions."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = _brand_assets_with_palette()
        mock_mcp_cls.return_value = mock_instance

        # Mock the chain
        sample_output = _sample_composition_output()
        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = sample_output
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = "format instructions"
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state()
        result = await composition_analyst_node(state)

        assert result["current_stage"] == "generation"
        assert result["brand_assets"]["color_palette"] == {"primary": ["#FF0000", "#0000FF"]}
        assert len(result["compositions"]) == 3
        assert result["product_attributes"]["category"] == "electronics"
        mock_instance.get_brand_assets.assert_awaited_once_with("brand-123")

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_compositions_are_domain_objects(self, mock_mcp_cls, mock_build_chain):
        """Compositions returned should be Composition dataclass instances."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = _brand_assets_with_palette()
        mock_mcp_cls.return_value = mock_instance

        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = _sample_composition_output()
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = ""
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state()
        result = await composition_analyst_node(state)

        for comp in result["compositions"]:
            assert isinstance(comp, Composition)
            assert comp.id is not None
            assert isinstance(comp.camera_angle, str)
            assert isinstance(comp.lighting_style, str)
            assert isinstance(comp.background, dict)
            assert isinstance(comp.prop_suggestions, list)

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_chain_receives_brand_context(self, mock_mcp_cls, mock_build_chain):
        """The chain should be invoked with brand colors and styles."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = _brand_assets_with_palette()
        mock_mcp_cls.return_value = mock_instance

        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = _sample_composition_output()
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = "fmt"
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state(
            product=Product(
                id=uuid4(),
                image=_make_png(),
                name="Headphones",
                description="Wireless headphones",
                category="electronics",
            )
        )
        result = await composition_analyst_node(state)

        call_kwargs = mock_chain.ainvoke.call_args[0][0]
        assert call_kwargs["product_name"] == "Headphones"
        assert call_kwargs["product_description"] == "Wireless headphones"
        assert call_kwargs["product_category"] == "electronics"
        assert "#FF0000" in call_kwargs["brand_colors"]
        assert "minimalist" in call_kwargs["brand_styles"]
        assert call_kwargs["format_instructions"] == "fmt"

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_each_composition_has_required_fields(self, mock_mcp_cls, mock_build_chain):
        """Each composition must include camera_angle, lighting_style, background, props."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = _brand_assets_with_palette()
        mock_mcp_cls.return_value = mock_instance

        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = _sample_composition_output()
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = ""
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state()
        result = await composition_analyst_node(state)

        for comp in result["compositions"]:
            assert comp.camera_angle != ""
            assert comp.lighting_style != ""
            assert "description" in comp.background or "type" in comp.background

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_product_attributes_returned(self, mock_mcp_cls, mock_build_chain):
        """Node should return product_attributes from the chain output."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = _brand_assets_with_palette()
        mock_mcp_cls.return_value = mock_instance

        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = _sample_composition_output()
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = ""
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state()
        result = await composition_analyst_node(state)

        attrs = result["product_attributes"]
        assert "category" in attrs
        assert "color_palette" in attrs
        assert "key_features" in attrs

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_fails_on_invalid_image(self, mock_mcp_cls):
        """When the product image is invalid, node returns failed stage."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = {"color_palette": {}}
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state(
            product=Product(id=uuid4(), image=b"bad-data", name="Bad Image")
        )
        result = await composition_analyst_node(state)

        assert result["current_stage"] == "failed"
        assert len(result["errors"]) == 1
        assert result["errors"][0]["agent"] == "CompositionAnalyst"
        assert "Image quality insufficient" in result["errors"][0]["message"]

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_fails_on_undersized_image(self, mock_mcp_cls):
        """When the product image is too small, node returns failed stage."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = {"color_palette": {}}
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state(
            product=Product(id=uuid4(), image=_make_png(50, 50), name="Tiny")
        )
        result = await composition_analyst_node(state)

        assert result["current_stage"] == "failed"
        assert "50x50" in result["errors"][0]["message"]

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_fails_on_mcp_error(self, mock_mcp_cls):
        """When MCP connector raises, node returns failed stage with error."""
        from src.services.mcp_connector import MCPConnectorError

        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.side_effect = MCPConnectorError("server down")
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state()
        result = await composition_analyst_node(state)

        assert result["current_stage"] == "failed"
        assert len(result["errors"]) == 1
        assert "brand assets" in result["errors"][0]["message"].lower()
        assert result["errors"][0]["stage"] == "analysis"
        assert result["errors"][0]["recoverable"] is False

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_error_contains_timestamp(self, mock_mcp_cls):
        """Error entries should include a timestamp."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = {"color_palette": {}}
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state(
            product=Product(id=uuid4(), image=b"bad", name="Bad")
        )
        result = await composition_analyst_node(state)

        assert "timestamp" in result["errors"][0]

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_empty_image_fails(self, mock_mcp_cls):
        """When the product image is empty bytes, node returns failed stage."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = {"color_palette": {}}
        mock_mcp_cls.return_value = mock_instance

        state = _minimal_state(
            product=Product(id=uuid4(), image=b"", name="Empty")
        )
        result = await composition_analyst_node(state)

        assert result["current_stage"] == "failed"
        assert "empty" in result["errors"][0]["message"].lower()

    @pytest.mark.asyncio
    @patch("src.agents.composition_analyst.build_composition_chain")
    @patch("src.agents.composition_analyst.MCPConnector")
    async def test_defaults_for_missing_product_fields(self, mock_mcp_cls, mock_build_chain):
        """When product description/category are None, defaults are used."""
        mock_instance = AsyncMock()
        mock_instance.get_brand_assets.return_value = {"color_palette": {}}
        mock_mcp_cls.return_value = mock_instance

        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = _sample_composition_output()
        mock_parser = MagicMock()
        mock_parser.get_format_instructions.return_value = ""
        mock_build_chain.return_value = (mock_chain, mock_parser)

        state = _minimal_state(
            product=Product(id=uuid4(), image=_make_png(), name="Widget")
        )
        result = await composition_analyst_node(state)

        call_kwargs = mock_chain.ainvoke.call_args[0][0]
        assert call_kwargs["product_description"] == ""
        assert call_kwargs["product_category"] == "general"
