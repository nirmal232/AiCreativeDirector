"""Checkpoint recovery helpers for the Creative Director workflow.

This module provides helper functions that complement the
:class:`CreativeDirector.resume_workflow` method by analysing existing
workflow state to determine the appropriate recovery point and preparing
a clean state for resumption.

The recovery logic inspects which data already exists in the state to
decide where the workflow should resume from:

* ``evaluated_images`` present → resume from ``finalize_results``
* ``generated_images`` present → resume from ``brand_evaluator``
* ``compositions`` present → resume from ``image_generator``
* otherwise → restart from ``composition_analyst``

Validates: Requirements 5.6
"""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Maps a recovery stage to the LangGraph node that should execute next.
RECOVERY_NODE_MAP: Dict[str, str] = {
    "completed": "finalize_results",
    "evaluation": "brand_evaluator",
    "generation": "image_generator",
    "analysis": "composition_analyst",
}


def determine_recovery_stage(state: Dict[str, Any]) -> str:
    """Determine the recovery stage based on what data exists in the state.

    Examines the state dict to find the furthest point the workflow
    reached before failing:

    * If ``evaluated_images`` exist the workflow reached evaluation and
      only needs finalisation → ``"completed"``.
    * If ``generated_images`` exist the workflow generated images but
      hasn't evaluated them → ``"evaluation"``.
    * If ``compositions`` exist the workflow analysed the product but
      hasn't generated images → ``"generation"``.
    * Otherwise the workflow needs to start from scratch →
      ``"analysis"``.

    Parameters
    ----------
    state:
        The workflow state dictionary (``CreativeDirectorState``).

    Returns
    -------
    str
        One of ``"completed"``, ``"evaluation"``, ``"generation"``, or
        ``"analysis"``.
    """
    if state.get("evaluated_images"):
        return "completed"
    if state.get("generated_images"):
        return "evaluation"
    if state.get("compositions"):
        return "generation"
    return "analysis"


def prepare_recovery_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare a clean state dict for workflow resumption.

    Creates a shallow copy of *state*, clears accumulated errors, and
    sets ``current_stage`` to the recovery point determined by
    :func:`determine_recovery_stage`.

    Parameters
    ----------
    state:
        The workflow state dictionary retrieved from the checkpointer.

    Returns
    -------
    dict
        A new state dict ready to be passed to ``app.ainvoke``.
    """
    recovery_stage = determine_recovery_stage(state)

    recovery_state = state.copy()
    recovery_state["errors"] = []
    recovery_state["current_stage"] = recovery_stage

    logger.info(
        "Prepared recovery state for workflow %s – resuming from stage '%s'",
        state.get("workflow_id", "<unknown>"),
        recovery_stage,
    )

    return recovery_state


async def resume_workflow(app: Any, workflow_id: str) -> Dict[str, Any]:
    """Resume a failed workflow from its PostgreSQL checkpoint.

    Retrieves the last persisted state via the LangGraph checkpointer.
    If the workflow's ``current_stage`` is ``"failed"`` the state is
    cleaned up via :func:`prepare_recovery_state` before re-invoking the
    graph.  Otherwise the graph is simply continued from the last
    checkpoint.

    Parameters
    ----------
    app:
        The compiled LangGraph application (with a checkpointer).
    workflow_id:
        The unique identifier of the workflow to resume.

    Returns
    -------
    dict
        The final state dict produced by the resumed workflow.

    Raises
    ------
    FileNotFoundError
        If no checkpoint exists for *workflow_id*.
    """
    config = {"configurable": {"thread_id": workflow_id}}

    state = await app.aget_state(config)
    if state is None or not getattr(state, "values", None):
        raise FileNotFoundError(f"Workflow {workflow_id} not found")

    if state.values.get("current_stage") == "failed":
        recovery_state = prepare_recovery_state(state.values)
        logger.info(
            "Resuming failed workflow %s from recovery stage '%s'",
            workflow_id,
            recovery_state["current_stage"],
        )
        return await app.ainvoke(recovery_state, config)

    # Workflow is not in a failed state – continue from last checkpoint
    logger.info("Continuing workflow %s from last checkpoint", workflow_id)
    return await app.ainvoke(None, config)
