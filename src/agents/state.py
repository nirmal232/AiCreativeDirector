"""LangGraph state definition for the Creative Director workflow.

This module defines the typed state that flows through all LangGraph nodes,
using Annotated types with reducers for list accumulation.
"""

from operator import add
from typing import Annotated, List, Optional, TypedDict

from src.models.domain import Composition, EvaluatedImage, GeneratedImage, Product


def _replace(_, new):
    """Reducer that replaces the old value with the new value."""
    return new


class CreativeDirectorState(TypedDict):
    """Typed state for the LangGraph Creative Director workflow.

    Fields use ``Annotated`` types with reducers so that LangGraph can
    merge partial state updates returned by each node:

    * ``add`` – list fields accumulate across nodes (e.g. images, errors).
    * ``_replace`` – scalar/optional fields are overwritten with the latest value.
    """

    # Input
    product: Product
    brand_id: str

    # Composition Analyst outputs
    product_attributes: Annotated[Optional[dict], _replace]
    compositions: Annotated[List[Composition], _replace]

    # Image Generator outputs
    generated_images: Annotated[List[GeneratedImage], add]
    generation_errors: Annotated[List[dict], add]

    # Brand Evaluator outputs
    evaluated_images: Annotated[List[EvaluatedImage], add]

    # Workflow metadata
    workflow_id: str
    current_stage: Annotated[str, _replace]
    errors: Annotated[List[dict], add]

    # MCP cached data
    brand_assets: Annotated[Optional[dict], _replace]
    brand_guidelines: Annotated[Optional[dict], _replace]
