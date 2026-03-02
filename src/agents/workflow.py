"""LangGraph workflow definition for the Creative Director pipeline.

This module defines the multi-agent workflow graph with conditional routing
and optional PostgreSQL checkpointing via ``AsyncPostgresSaver``.

Nodes:
    composition_analyst – analyses the product and suggests compositions
    image_generator     – generates image variations from compositions
    brand_evaluator     – evaluates images against brand guidelines
    finalize_results    – sorts and finalises the workflow output

Conditional edges:
    route_after_analysis  – skips to END when no compositions are produced
    route_after_generation – skips to END when no images are generated
"""

from __future__ import annotations

from typing import Any, Optional

from langgraph.graph import END, StateGraph

from src.agents.brand_evaluator import brand_evaluator_node
from src.agents.composition_analyst import composition_analyst_node
from src.agents.image_generator import image_generator_node
from src.agents.state import CreativeDirectorState



async def finalize_results_node(state: CreativeDirectorState) -> dict:
    """Finalize the workflow by sorting results and determining status.

    Sorts evaluated images by evaluation score in descending order and
    determines the overall workflow status:

    * ``"completed"`` – all images evaluated successfully, no generation errors.
    * ``"partial_failure"`` – some images generated but generation errors occurred.
    * ``"failed"`` – no images were generated at all.

    Returns a partial state dict consumed by the LangGraph reducer.
    """
    generation_errors = state.get("generation_errors", [])
    evaluated_images = state.get("evaluated_images", [])

    if generation_errors and evaluated_images:
        status = "partial_failure"
    elif evaluated_images:
        status = "completed"
    else:
        status = "failed"

    # Sort evaluated images by score descending
    sorted_images = sorted(
        evaluated_images,
        key=lambda x: x.evaluation.get("score", 0),
        reverse=True,
    )

    return {
        "evaluated_images": sorted_images,
        "current_stage": "failed" if status == "failed" else "completed",
    }



# ---------------------------------------------------------------------------
# Conditional edge routing functions
# ---------------------------------------------------------------------------


def route_after_analysis(state: CreativeDirectorState) -> str:
    """Route after composition analysis based on results.

    Returns ``"image_generator"`` when compositions exist, otherwise ``END``
    to terminate the workflow early.
    """
    if not state.get("compositions"):
        return END
    return "image_generator"


def route_after_generation(state: CreativeDirectorState) -> str:
    """Route after image generation based on results.

    Returns ``"brand_evaluator"`` when generated images exist, otherwise
    ``END`` to terminate the workflow early.
    """
    if not state.get("generated_images"):
        return END
    return "brand_evaluator"


# ---------------------------------------------------------------------------
# Workflow graph builder
# ---------------------------------------------------------------------------


def build_workflow_graph() -> StateGraph:
    """Build the LangGraph ``StateGraph`` with nodes and edges.

    This is a pure graph-construction helper that does **not** compile the
    graph.  It is used internally by :func:`create_workflow` and is also
    useful for testing the graph structure without a database.
    """
    workflow = StateGraph(CreativeDirectorState)

    # Nodes
    workflow.add_node("composition_analyst", composition_analyst_node)
    workflow.add_node("image_generator", image_generator_node)
    workflow.add_node("brand_evaluator", brand_evaluator_node)
    workflow.add_node("finalize_results", finalize_results_node)

    # Edges
    workflow.add_edge("__start__", "composition_analyst")
    workflow.add_conditional_edges("composition_analyst", route_after_analysis)
    workflow.add_conditional_edges("image_generator", route_after_generation)
    workflow.add_edge("brand_evaluator", "finalize_results")
    workflow.add_edge("finalize_results", END)

    return workflow


async def create_workflow(
    database_url: Optional[str] = None,
    *,
    checkpointer: Any = None,
) -> Any:
    """Create and compile the LangGraph workflow.

    Parameters
    ----------
    database_url:
        PostgreSQL connection string.  When provided (and *checkpointer* is
        ``None``), an ``AsyncPostgresSaver`` is created and set up
        automatically.
    checkpointer:
        An explicit checkpointer instance.  Takes precedence over
        *database_url* when both are supplied.  Pass ``False`` to compile
        without any checkpointer (useful for tests).

    Returns
    -------
    Compiled LangGraph application ready for ``ainvoke`` / ``astream``.
    """
    workflow = build_workflow_graph()

    if checkpointer is False:
        # Explicitly requested: no checkpointer
        return workflow.compile()

    if checkpointer is not None:
        return workflow.compile(checkpointer=checkpointer)

    if database_url is not None:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        pg_checkpointer = AsyncPostgresSaver.from_conn_string(database_url)
        await pg_checkpointer.setup()
        return workflow.compile(checkpointer=pg_checkpointer)

    # No checkpointer and no database URL – compile without persistence
    return workflow.compile()
