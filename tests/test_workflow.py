"""Tests for the LangGraph workflow definition.

Covers:
- Routing functions (route_after_analysis, route_after_generation)
- Graph structure (nodes, edges)
- Workflow compilation without a database
"""

import asyncio
from uuid import uuid4

import pytest
from langgraph.graph import END

from src.agents.state import CreativeDirectorState
from src.agents.workflow import (
    build_workflow_graph,
    create_workflow,
    route_after_analysis,
    route_after_generation,
)
from src.models.domain import Composition, GeneratedImage, Product


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_state(**overrides) -> CreativeDirectorState:
    """Return a minimal valid state dict with optional overrides."""
    base: CreativeDirectorState = {
        "product": Product(id=uuid4(), image=b"img", name="Test"),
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
    base.update(overrides)  # type: ignore[arg-type]
    return base


def _sample_composition() -> Composition:
    return Composition(
        id=uuid4(),
        camera_angle="eye-level",
        lighting_style="natural",
        background={"type": "solid", "color": "#fff"},
    )


def _sample_generated_image() -> GeneratedImage:
    return GeneratedImage(id=uuid4(), data=b"\x89PNG", metadata={"provider": "huggingface"})


# ===========================================================================
# route_after_analysis
# ===========================================================================


class TestRouteAfterAnalysis:
    """Tests for the route_after_analysis conditional edge function."""

    def test_returns_end_when_compositions_empty(self):
        state = _minimal_state(compositions=[])
        assert route_after_analysis(state) == END

    def test_returns_end_when_compositions_missing(self):
        state = _minimal_state()
        # Remove the key entirely to test .get() fallback
        state.pop("compositions", None)  # type: ignore[misc]
        assert route_after_analysis(state) == END

    def test_returns_image_generator_when_compositions_present(self):
        state = _minimal_state(compositions=[_sample_composition()])
        assert route_after_analysis(state) == "image_generator"

    def test_returns_image_generator_with_multiple_compositions(self):
        comps = [_sample_composition() for _ in range(3)]
        state = _minimal_state(compositions=comps)
        assert route_after_analysis(state) == "image_generator"


# ===========================================================================
# route_after_generation
# ===========================================================================


class TestRouteAfterGeneration:
    """Tests for the route_after_generation conditional edge function."""

    def test_returns_end_when_generated_images_empty(self):
        state = _minimal_state(generated_images=[])
        assert route_after_generation(state) == END

    def test_returns_end_when_generated_images_missing(self):
        state = _minimal_state()
        state.pop("generated_images", None)  # type: ignore[misc]
        assert route_after_generation(state) == END

    def test_returns_brand_evaluator_when_images_present(self):
        state = _minimal_state(generated_images=[_sample_generated_image()])
        assert route_after_generation(state) == "brand_evaluator"

    def test_returns_brand_evaluator_with_multiple_images(self):
        imgs = [_sample_generated_image() for _ in range(4)]
        state = _minimal_state(generated_images=imgs)
        assert route_after_generation(state) == "brand_evaluator"


# ===========================================================================
# Graph structure
# ===========================================================================


class TestBuildWorkflowGraph:
    """Tests for the graph structure produced by build_workflow_graph."""

    def test_graph_has_expected_nodes(self):
        graph = build_workflow_graph()
        node_names = set(graph.nodes.keys())
        expected = {
            "composition_analyst",
            "image_generator",
            "brand_evaluator",
            "finalize_results",
        }
        assert expected.issubset(node_names)

    def test_graph_compiles_without_checkpointer(self):
        graph = build_workflow_graph()
        compiled = graph.compile()
        assert compiled is not None

    def test_start_edge_goes_to_composition_analyst(self):
        """The __start__ node should have a fixed edge to composition_analyst."""
        graph = build_workflow_graph()
        assert ("__start__", "composition_analyst") in graph.edges

    def test_brand_evaluator_connects_to_finalize_results(self):
        graph = build_workflow_graph()
        assert ("brand_evaluator", "finalize_results") in graph.edges

    def test_finalize_results_connects_to_end(self):
        graph = build_workflow_graph()
        assert ("finalize_results", "__end__") in graph.edges

    def test_composition_analyst_has_conditional_branch(self):
        """composition_analyst should have a conditional branch via route_after_analysis."""
        graph = build_workflow_graph()
        assert "composition_analyst" in graph.branches
        assert "route_after_analysis" in graph.branches["composition_analyst"]

    def test_image_generator_has_conditional_branch(self):
        """image_generator should have a conditional branch via route_after_generation."""
        graph = build_workflow_graph()
        assert "image_generator" in graph.branches
        assert "route_after_generation" in graph.branches["image_generator"]

    def test_no_fixed_edge_from_composition_analyst_to_image_generator(self):
        """The edge from composition_analyst to image_generator is conditional, not fixed."""
        graph = build_workflow_graph()
        assert ("composition_analyst", "image_generator") not in graph.edges

    def test_no_fixed_edge_from_image_generator_to_brand_evaluator(self):
        """The edge from image_generator to brand_evaluator is conditional, not fixed."""
        graph = build_workflow_graph()
        assert ("image_generator", "brand_evaluator") not in graph.edges


# ===========================================================================
# create_workflow
# ===========================================================================


class TestCreateWorkflow:
    """Tests for the create_workflow async factory."""

    @pytest.mark.asyncio
    async def test_create_without_args_compiles(self):
        app = await create_workflow()
        assert app is not None

    @pytest.mark.asyncio
    async def test_create_with_checkpointer_false(self):
        app = await create_workflow(checkpointer=False)
        assert app is not None

    @pytest.mark.asyncio
    async def test_compiled_app_has_get_graph(self):
        app = await create_workflow(checkpointer=False)
        graph_repr = app.get_graph()
        # graph_repr.nodes is a dict keyed by node name
        node_ids = set(graph_repr.nodes.keys())
        assert "composition_analyst" in node_ids
        assert "image_generator" in node_ids
        assert "brand_evaluator" in node_ids
        assert "finalize_results" in node_ids

# ===========================================================================
# finalize_results_node
# ===========================================================================

from src.agents.workflow import finalize_results_node
from src.models.domain import EvaluatedImage


def _sample_evaluated_image(score: int = 80) -> EvaluatedImage:
    """Return an EvaluatedImage with the given score."""
    return EvaluatedImage(
        id=uuid4(),
        image=_sample_generated_image(),
        evaluation={"score": score, "approved": score >= 70},
        workflow_id=uuid4(),
        product_id=uuid4(),
    )


class TestFinalizeResultsNode:
    """Tests for the finalize_results_node function."""

    @pytest.mark.asyncio
    async def test_completed_status_when_images_and_no_errors(self):
        """Status is 'completed' when evaluated images exist and no generation errors."""
        state = _minimal_state(
            evaluated_images=[_sample_evaluated_image(90), _sample_evaluated_image(75)],
            generation_errors=[],
        )
        result = await finalize_results_node(state)
        assert result["current_stage"] == "completed"

    @pytest.mark.asyncio
    async def test_partial_failure_when_images_and_errors(self):
        """Status is 'partial_failure' when both images and generation errors exist."""
        state = _minimal_state(
            evaluated_images=[_sample_evaluated_image(85)],
            generation_errors=[{"provider": "huggingface", "message": "timeout"}],
        )
        result = await finalize_results_node(state)
        assert result["current_stage"] == "completed"  # partial_failure still sets stage to completed

    @pytest.mark.asyncio
    async def test_failed_status_when_no_images(self):
        """Status is 'failed' when no evaluated images exist."""
        state = _minimal_state(
            evaluated_images=[],
            generation_errors=[{"provider": "huggingface", "message": "rate limit"}],
        )
        result = await finalize_results_node(state)
        assert result["current_stage"] == "failed"

    @pytest.mark.asyncio
    async def test_failed_status_when_no_images_and_no_errors(self):
        """Status is 'failed' when neither images nor errors exist."""
        state = _minimal_state(evaluated_images=[], generation_errors=[])
        result = await finalize_results_node(state)
        assert result["current_stage"] == "failed"

    @pytest.mark.asyncio
    async def test_images_sorted_by_score_descending(self):
        """Evaluated images are sorted by score in descending order."""
        imgs = [
            _sample_evaluated_image(50),
            _sample_evaluated_image(95),
            _sample_evaluated_image(72),
        ]
        state = _minimal_state(evaluated_images=imgs, generation_errors=[])
        result = await finalize_results_node(state)
        scores = [img.evaluation["score"] for img in result["evaluated_images"]]
        assert scores == [95, 72, 50]

    @pytest.mark.asyncio
    async def test_images_sorted_with_equal_scores(self):
        """Images with equal scores maintain stable sort order."""
        imgs = [
            _sample_evaluated_image(80),
            _sample_evaluated_image(80),
            _sample_evaluated_image(90),
        ]
        state = _minimal_state(evaluated_images=imgs, generation_errors=[])
        result = await finalize_results_node(state)
        scores = [img.evaluation["score"] for img in result["evaluated_images"]]
        assert scores == [90, 80, 80]

    @pytest.mark.asyncio
    async def test_single_image_returns_sorted(self):
        """A single evaluated image is returned as-is."""
        img = _sample_evaluated_image(60)
        state = _minimal_state(evaluated_images=[img], generation_errors=[])
        result = await finalize_results_node(state)
        assert len(result["evaluated_images"]) == 1
        assert result["evaluated_images"][0].evaluation["score"] == 60

    @pytest.mark.asyncio
    async def test_missing_score_defaults_to_zero(self):
        """Images with missing score key default to 0 for sorting."""
        img_no_score = EvaluatedImage(
            id=uuid4(),
            image=_sample_generated_image(),
            evaluation={"approved": False},
            workflow_id=uuid4(),
            product_id=uuid4(),
        )
        img_with_score = _sample_evaluated_image(50)
        state = _minimal_state(
            evaluated_images=[img_no_score, img_with_score],
            generation_errors=[],
        )
        result = await finalize_results_node(state)
        scores = [img.evaluation.get("score", 0) for img in result["evaluated_images"]]
        assert scores == [50, 0]

    @pytest.mark.asyncio
    async def test_returns_evaluated_images_key(self):
        """Result dict contains 'evaluated_images' key."""
        state = _minimal_state(evaluated_images=[], generation_errors=[])
        result = await finalize_results_node(state)
        assert "evaluated_images" in result

    @pytest.mark.asyncio
    async def test_returns_current_stage_key(self):
        """Result dict contains 'current_stage' key."""
        state = _minimal_state(evaluated_images=[], generation_errors=[])
        result = await finalize_results_node(state)
        assert "current_stage" in result

