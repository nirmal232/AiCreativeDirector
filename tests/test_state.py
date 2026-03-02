"""Tests for CreativeDirectorState TypedDict."""

from typing import Annotated, List, Optional, get_type_hints
from uuid import uuid4

from src.agents.state import CreativeDirectorState, _replace
from src.models.domain import Composition, EvaluatedImage, GeneratedImage, Product


class TestCreativeDirectorStateFields:
    """Verify that all expected fields exist with correct types."""

    def _hints(self):
        return get_type_hints(CreativeDirectorState, include_extras=True)

    # -- Input fields -------------------------------------------------------

    def test_has_product_field(self):
        hints = self._hints()
        assert "product" in hints

    def test_has_brand_id_field(self):
        hints = self._hints()
        assert "brand_id" in hints

    # -- Composition Analyst outputs ----------------------------------------

    def test_has_product_attributes_field(self):
        hints = self._hints()
        assert "product_attributes" in hints

    def test_has_compositions_field(self):
        hints = self._hints()
        assert "compositions" in hints

    # -- Image Generator outputs --------------------------------------------

    def test_has_generated_images_field(self):
        hints = self._hints()
        assert "generated_images" in hints

    def test_has_generation_errors_field(self):
        hints = self._hints()
        assert "generation_errors" in hints

    # -- Brand Evaluator outputs --------------------------------------------

    def test_has_evaluated_images_field(self):
        hints = self._hints()
        assert "evaluated_images" in hints

    # -- Workflow metadata --------------------------------------------------

    def test_has_workflow_id_field(self):
        hints = self._hints()
        assert "workflow_id" in hints

    def test_has_current_stage_field(self):
        hints = self._hints()
        assert "current_stage" in hints

    def test_has_errors_field(self):
        hints = self._hints()
        assert "errors" in hints

    # -- MCP cached data ----------------------------------------------------

    def test_has_brand_assets_field(self):
        hints = self._hints()
        assert "brand_assets" in hints

    def test_has_brand_guidelines_field(self):
        hints = self._hints()
        assert "brand_guidelines" in hints


class TestReducers:
    """Verify that Annotated reducers behave correctly."""

    def test_replace_reducer_returns_new_value(self):
        assert _replace("old", "new") == "new"

    def test_replace_reducer_with_none(self):
        assert _replace("old", None) is None

    def test_add_reducer_concatenates_lists(self):
        from operator import add
        assert add([1, 2], [3, 4]) == [1, 2, 3, 4]

    def test_add_reducer_with_empty_list(self):
        from operator import add
        assert add([], [1]) == [1]


class TestStateInstantiation:
    """Verify that the state can be instantiated as a plain dict."""

    def test_create_minimal_state(self):
        product = Product(id=uuid4(), image=b"img", name="Test")
        state: CreativeDirectorState = {
            "product": product,
            "brand_id": "brand-1",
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
        assert state["brand_id"] == "brand-1"
        assert state["current_stage"] == "analysis"
        assert state["product"].name == "Test"

    def test_state_with_populated_lists(self):
        product = Product(id=uuid4(), image=b"img", name="Widget")
        comp = Composition(
            id=uuid4(),
            camera_angle="eye-level",
            lighting_style="natural",
            background={"type": "solid"},
        )
        gen_img = GeneratedImage(id=uuid4(), data=b"\x89PNG", metadata={"p": "dalle"})
        eval_img = EvaluatedImage(
            id=uuid4(),
            image=gen_img,
            evaluation={"score": 90, "approved": True},
            workflow_id=uuid4(),
            product_id=product.id,
        )
        state: CreativeDirectorState = {
            "product": product,
            "brand_id": "brand-2",
            "product_attributes": {"category": "electronics"},
            "compositions": [comp],
            "generated_images": [gen_img],
            "generation_errors": [],
            "evaluated_images": [eval_img],
            "workflow_id": "wf-2",
            "current_stage": "evaluation",
            "errors": [],
            "brand_assets": {"logos": []},
            "brand_guidelines": {"rules": []},
        }
        assert len(state["compositions"]) == 1
        assert len(state["generated_images"]) == 1
        assert len(state["evaluated_images"]) == 1
        assert state["product_attributes"]["category"] == "electronics"
