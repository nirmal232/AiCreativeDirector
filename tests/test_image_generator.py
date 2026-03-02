"""Tests for the Image Generator agent tools.

Covers:
- build_prompt_from_composition: prompt construction from Composition + Product
- hf_generate: HuggingFace Inference API tool (mocked)
- generate_with_retry: retry wrapper
- image_generator_node: LangGraph node
"""

from __future__ import annotations

import base64
import io
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from PIL import Image

from src.agents.image_generator import (
    build_prompt_from_composition,
    generate_with_retry,
    hf_generate,
)
from src.models.domain import Composition, Product


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _product(**overrides) -> Product:
    defaults = {
        "id": uuid4(),
        "image": b"fake-image",
        "name": "Premium Headphones",
        "description": "Wireless noise-canceling headphones",
        "category": "electronics",
    }
    defaults.update(overrides)
    return Product(**defaults)


def _composition(**overrides) -> Composition:
    defaults = {
        "id": uuid4(),
        "camera_angle": "eye-level",
        "lighting_style": "studio",
        "background": {"type": "solid", "color": "#FFFFFF", "description": "Clean white backdrop"},
        "prop_suggestions": ["wooden table", "plant"],
        "style_notes": "Minimalist aesthetic",
    }
    defaults.update(overrides)
    return Composition(**defaults)


def _make_pil_image() -> Image.Image:
    """Create a minimal PIL image for mocking HF responses."""
    return Image.new("RGB", (64, 64), color=(128, 128, 128))


# ---------------------------------------------------------------------------
# build_prompt_from_composition tests
# ---------------------------------------------------------------------------


class TestBuildPromptFromComposition:
    """Tests for the build_prompt_from_composition helper."""

    def test_includes_product_name(self):
        product = _product(name="Fancy Watch")
        comp = _composition()
        prompt = build_prompt_from_composition(comp, product)
        assert "Fancy Watch" in prompt

    def test_includes_camera_angle(self):
        comp = _composition(camera_angle="high-angle")
        prompt = build_prompt_from_composition(comp, _product())
        assert "high-angle" in prompt

    def test_includes_lighting_style(self):
        comp = _composition(lighting_style="dramatic")
        prompt = build_prompt_from_composition(comp, _product())
        assert "dramatic" in prompt

    def test_includes_background_description(self):
        comp = _composition(background={"description": "Sunset beach scene"})
        prompt = build_prompt_from_composition(comp, _product())
        assert "Sunset beach scene" in prompt

    def test_background_defaults_to_neutral(self):
        comp = _composition(background={})
        prompt = build_prompt_from_composition(comp, _product())
        assert "neutral" in prompt

    def test_includes_prop_suggestions(self):
        comp = _composition(prop_suggestions=["vase", "book"])
        prompt = build_prompt_from_composition(comp, _product())
        assert "vase" in prompt
        assert "book" in prompt

    def test_empty_props_omitted(self):
        comp = _composition(prop_suggestions=[])
        prompt = build_prompt_from_composition(comp, _product())
        assert "Props:" not in prompt

    def test_includes_style_notes(self):
        comp = _composition(style_notes="Warm tones, cozy feel")
        prompt = build_prompt_from_composition(comp, _product())
        assert "Warm tones, cozy feel" in prompt

    def test_empty_style_notes_omitted(self):
        comp = _composition(style_notes="")
        prompt = build_prompt_from_composition(comp, _product())
        assert "Style notes:" not in prompt

    def test_includes_product_description(self):
        product = _product(description="A luxury timepiece")
        prompt = build_prompt_from_composition(_composition(), product)
        assert "A luxury timepiece" in prompt

    def test_includes_product_category(self):
        product = _product(category="jewelry")
        prompt = build_prompt_from_composition(_composition(), product)
        assert "jewelry" in prompt

    def test_omits_description_when_none(self):
        product = _product(description=None)
        prompt = build_prompt_from_composition(_composition(), product)
        assert "Product description:" not in prompt

    def test_omits_category_when_none(self):
        product = _product(category=None)
        prompt = build_prompt_from_composition(_composition(), product)
        assert "Category:" not in prompt

    def test_ends_with_quality_statement(self):
        prompt = build_prompt_from_composition(_composition(), _product())
        assert prompt.strip().endswith("High quality, commercial photography, 8k resolution.")

    def test_non_dict_background_defaults_to_neutral(self):
        """If background is not a dict, fall back to 'neutral'."""
        comp = _composition(background="not-a-dict")
        prompt = build_prompt_from_composition(comp, _product())
        assert "neutral" in prompt


# ---------------------------------------------------------------------------
# hf_generate tool tests
# ---------------------------------------------------------------------------


class TestHfGenerate:
    """Tests for the hf_generate LangChain tool (mocked HuggingFace client)."""

    @patch.dict("os.environ", {"HF_API_TOKEN": "test-hf-token"})
    @patch("src.agents.image_generator.InferenceClient")
    async def test_returns_image_data_and_provider(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.text_to_image.return_value = _make_pil_image()
        mock_client_cls.return_value = mock_client

        result = await hf_generate.ainvoke({"prompt": "test prompt"})

        assert result["provider"] == "huggingface"
        # Should be valid base64
        decoded = base64.b64decode(result["data"])
        assert len(decoded) > 0

    @patch.dict("os.environ", {"HF_API_TOKEN": "test-hf-token"})
    @patch("src.agents.image_generator.InferenceClient")
    async def test_sends_correct_params(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.text_to_image.return_value = _make_pil_image()
        mock_client_cls.return_value = mock_client

        await hf_generate.ainvoke(
            {"prompt": "my prompt", "model": "custom/model", "style": "cinematic"}
        )

        call_args = mock_client.text_to_image.call_args
        assert "my prompt cinematic" in call_args[0][0]
        assert call_args[1]["model"] == "custom/model"

    @patch.dict("os.environ", {"HF_API_TOKEN": "test-hf-token"})
    @patch("src.agents.image_generator.InferenceClient")
    async def test_passes_api_token(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.text_to_image.return_value = _make_pil_image()
        mock_client_cls.return_value = mock_client

        await hf_generate.ainvoke({"prompt": "test"})

        mock_client_cls.assert_called_once_with(token="test-hf-token")

    @patch.dict("os.environ", {"HF_API_TOKEN": "test-hf-token"})
    @patch("src.agents.image_generator.InferenceClient")
    async def test_raises_on_api_error(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.text_to_image.side_effect = Exception("API error")
        mock_client_cls.return_value = mock_client

        with pytest.raises(Exception, match="API error"):
            await hf_generate.ainvoke({"prompt": "test"})

    @patch.dict("os.environ", {"HF_API_TOKEN": "test-hf-token"})
    @patch("src.agents.image_generator.InferenceClient")
    async def test_default_model(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.text_to_image.return_value = _make_pil_image()
        mock_client_cls.return_value = mock_client

        await hf_generate.ainvoke({"prompt": "test"})

        call_kwargs = mock_client.text_to_image.call_args[1]
        assert call_kwargs["model"] == "black-forest-labs/FLUX.1-schnell"


# ---------------------------------------------------------------------------
# generate_with_retry tests
# ---------------------------------------------------------------------------


class TestGenerateWithRetry:
    """Tests for the generate_with_retry wrapper (Requirement 2.5)."""

    @pytest.fixture(autouse=True)
    def _no_wait(self):
        from tenacity import wait_none
        original_wait = generate_with_retry.retry.wait
        generate_with_retry.retry.wait = wait_none()
        yield
        generate_with_retry.retry.wait = original_wait

    async def test_returns_result_on_first_success(self):
        tool_func = AsyncMock()
        tool_func.ainvoke = AsyncMock(return_value={"data": "img", "provider": "test"})
        result = await generate_with_retry(tool_func, prompt="hello")
        assert result == {"data": "img", "provider": "test"}
        assert tool_func.ainvoke.call_count == 1

    async def test_retries_on_failure_then_succeeds(self):
        tool_func = AsyncMock()
        tool_func.ainvoke = AsyncMock(
            side_effect=[RuntimeError("transient"), {"data": "ok", "provider": "test"}]
        )
        result = await generate_with_retry(tool_func, prompt="hello")
        assert result == {"data": "ok", "provider": "test"}
        assert tool_func.ainvoke.call_count == 2

    async def test_raises_after_three_failures(self):
        tool_func = AsyncMock()
        tool_func.ainvoke = AsyncMock(side_effect=RuntimeError("permanent"))
        with pytest.raises(RuntimeError, match="permanent"):
            await generate_with_retry(tool_func, prompt="hello")
        assert tool_func.ainvoke.call_count == 3

    async def test_passes_kwargs_to_tool(self):
        tool_func = AsyncMock()
        tool_func.ainvoke = AsyncMock(return_value={"data": "x", "provider": "p"})
        await generate_with_retry(tool_func, prompt="p", model="custom/model")
        tool_func.ainvoke.assert_called_once_with({"prompt": "p", "model": "custom/model"})


# ---------------------------------------------------------------------------
# image_generator_node tests
# ---------------------------------------------------------------------------


class TestImageGeneratorNode:
    """Tests for the image_generator_node LangGraph node function."""

    def _make_state(self, compositions=None) -> dict:
        product = _product()
        if compositions is None:
            compositions = [_composition()]
        return {
            "product": product,
            "brand_id": "brand-1",
            "compositions": compositions,
            "generated_images": [],
            "generation_errors": [],
            "workflow_id": "wf-test-123",
            "current_stage": "generation",
        }

    def _fake_b64_data(self) -> str:
        return base64.b64encode(b"fake-image-bytes").decode()

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_generates_4_images_per_composition(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage.store = AsyncMock(return_value="/tmp/stored.png")
        mock_storage_cls.return_value = mock_storage

        mock_retry.return_value = {"data": self._fake_b64_data(), "provider": "huggingface"}

        from src.agents.image_generator import image_generator_node
        state = self._make_state(compositions=[_composition()])
        result = await image_generator_node(state)

        assert len(result["generated_images"]) == 4
        assert mock_retry.call_count == 4

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_generates_4_images_per_each_composition(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage.store = AsyncMock(return_value="/tmp/stored.png")
        mock_storage_cls.return_value = mock_storage

        mock_retry.return_value = {"data": self._fake_b64_data(), "provider": "huggingface"}

        from src.agents.image_generator import image_generator_node
        comps = [_composition(), _composition(), _composition()]
        state = self._make_state(compositions=comps)
        result = await image_generator_node(state)

        assert len(result["generated_images"]) == 12
        assert mock_retry.call_count == 12

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_stores_images_with_metadata(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage.store = AsyncMock(return_value="/tmp/wf-test-123/img.png")
        mock_storage_cls.return_value = mock_storage

        mock_retry.return_value = {"data": self._fake_b64_data(), "provider": "huggingface"}

        from src.agents.image_generator import image_generator_node
        state = self._make_state()
        result = await image_generator_node(state)

        assert mock_storage.store.call_count == 4
        img = result["generated_images"][0]
        assert "composition" in img.metadata
        assert "product_id" in img.metadata
        assert img.metadata["provider"] == "huggingface"
        assert img.metadata["storage_path"] == "/tmp/wf-test-123/img.png"

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_logs_errors_when_generation_fails(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        mock_retry.side_effect = RuntimeError("provider down")

        from src.agents.image_generator import image_generator_node
        state = self._make_state()
        result = await image_generator_node(state)

        assert len(result["generated_images"]) == 0
        assert len(result["generation_errors"]) == 4
        err = result["generation_errors"][0]
        assert err["provider"] == "huggingface"
        assert err["message"] == "provider down"
        assert err["retry_attempts"] == 3
        assert err["final_failure"] is True

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_sets_stage_to_evaluation_on_success(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage.store = AsyncMock(return_value="/tmp/img.png")
        mock_storage_cls.return_value = mock_storage
        mock_retry.return_value = {"data": self._fake_b64_data(), "provider": "huggingface"}

        from src.agents.image_generator import image_generator_node
        result = await image_generator_node(self._make_state())
        assert result["current_stage"] == "evaluation"

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_sets_stage_to_failed_when_no_images(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage
        mock_retry.side_effect = RuntimeError("fail")

        from src.agents.image_generator import image_generator_node
        result = await image_generator_node(self._make_state())
        assert result["current_stage"] == "failed"

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_empty_compositions_returns_empty(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage_cls.return_value = AsyncMock()

        from src.agents.image_generator import image_generator_node
        state = self._make_state(compositions=[])
        result = await image_generator_node(state)

        assert result["generated_images"] == []
        assert result["current_stage"] == "failed"
        mock_retry.assert_not_called()

    @patch("src.agents.image_generator.get_storage_config")
    @patch("src.agents.image_generator.ImageStorage")
    @patch("src.agents.image_generator.generate_with_retry")
    async def test_image_data_is_decoded_from_base64(
        self, mock_retry, mock_storage_cls, mock_config
    ):
        mock_config.return_value = {"type": "local", "local_path": "/tmp"}
        mock_storage = AsyncMock()
        mock_storage.store = AsyncMock(return_value="/tmp/img.png")
        mock_storage_cls.return_value = mock_storage

        raw_bytes = b"raw-image-data"
        b64_data = base64.b64encode(raw_bytes).decode()
        mock_retry.return_value = {"data": b64_data, "provider": "huggingface"}

        from src.agents.image_generator import image_generator_node
        result = await image_generator_node(self._make_state())
        assert result["generated_images"][0].data == raw_bytes
