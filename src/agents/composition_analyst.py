"""Composition Analyst agent node for the Creative Director workflow.

This module implements the composition_analyst_node LangGraph node function
that retrieves brand assets via MCP, validates product image quality, and
generates composition suggestions using a LangChain chain.
"""

from __future__ import annotations

import io
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List
from uuid import uuid4

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from huggingface_hub import InferenceClient
from PIL import Image
from pydantic import BaseModel, Field

from src.agents.state import CreativeDirectorState
from src.models.domain import Composition
from src.services.mcp_connector import MCPConnector, MCPConnectorError

logger = logging.getLogger(__name__)

# Minimum image dimensions for quality validation
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100


# ---------------------------------------------------------------------------
# Pydantic model for structured LLM output
# ---------------------------------------------------------------------------


class CompositionSuggestion(BaseModel):
    """A single composition suggestion from the LLM."""

    camera_angle: str = Field(description="Camera angle for the shot (e.g. eye-level, high-angle, low-angle)")
    lighting_style: str = Field(description="Lighting style (e.g. natural, studio, dramatic, soft)")
    background: Dict = Field(description="Background recommendation with 'type', optional 'color', and 'description' keys")
    prop_suggestions: List[str] = Field(default_factory=list, description="List of prop suggestions")
    style_notes: str = Field(default="", description="Additional style notes for the composition")


class CompositionOutput(BaseModel):
    """Structured output for composition analysis."""

    product_attributes: Dict = Field(description="Extracted product attributes including category, color_palette, dimensions, key_features")
    compositions: List[CompositionSuggestion] = Field(
        description="At least 3 distinct composition suggestions",
        min_length=3,
    )


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

COMPOSITION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert product photography director. "
        "Analyze the product and generate composition suggestions.\n\n"
        "Brand Color Palette: {brand_colors}\n"
        "Brand Style Preferences: {brand_styles}\n\n"
        "Generate at least 3 distinct composition suggestions that align with "
        "the brand guidelines. Each composition must include camera angle, "
        "lighting style, background, and prop suggestions.\n\n"
        "{format_instructions}",
    ),
    (
        "human",
        "Product: {product_name}\n"
        "Description: {product_description}\n"
        "Category: {product_category}",
    ),
])


# ---------------------------------------------------------------------------
# Chain factory
# ---------------------------------------------------------------------------


def build_composition_chain(
    *,
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3",
    temperature: float = 0.7,
    api_token: str | None = None,
) -> tuple:
    """Build the LangChain chain: prompt | llm | parser.

    Uses HuggingFace Inference API for text generation.

    Returns:
        A tuple of (chain, parser) so callers can access format_instructions.
    """
    parser = PydanticOutputParser(pydantic_object=CompositionOutput)

    from langchain_huggingface import HuggingFaceEndpoint

    llm = HuggingFaceEndpoint(
        repo_id=model_name,
        temperature=temperature,
        huggingfacehub_api_token=api_token or os.environ.get("HF_API_TOKEN", ""),
        max_new_tokens=1024,
    )

    chain = COMPOSITION_PROMPT | llm | parser
    return chain, parser


# ---------------------------------------------------------------------------
# Image quality validation
# ---------------------------------------------------------------------------


async def validate_image_quality(image_bytes: bytes) -> dict:
    """Validate that a product image meets minimum quality requirements.

    Checks:
    - The bytes can be decoded as a valid image by Pillow.
    - The image meets minimum dimension requirements (100x100).

    Returns:
        ``{"valid": True}`` when the image passes all checks, or
        ``{"valid": False, "reason": "..."}`` with a human-readable reason.
    """
    if not image_bytes:
        return {"valid": False, "reason": "Image data is empty"}

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
    except Exception:
        return {"valid": False, "reason": "Image data is not a valid image format"}

    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size
    except Exception:
        return {"valid": False, "reason": "Unable to read image dimensions"}

    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        return {
            "valid": False,
            "reason": (
                f"Image dimensions {width}x{height} are below the minimum "
                f"required {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}"
            ),
        }

    return {"valid": True}


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def composition_analyst_node(state: CreativeDirectorState) -> dict:
    """LangGraph node for composition analysis.

    Steps:
    1. Retrieve brand assets via MCPConnector.
    2. Validate product image quality.
    3. Build and invoke the LangChain chain to generate compositions.
    4. Convert parsed output into Composition domain objects.
    """
    brand_id = state["brand_id"]

    # --- 1. Retrieve brand assets via MCP ---
    mcp_connector = MCPConnector()
    try:
        brand_assets = await mcp_connector.get_brand_assets(brand_id)
    except MCPConnectorError as exc:
        logger.error("Failed to retrieve brand assets for %s: %s", brand_id, exc)
        return {
            "current_stage": "failed",
            "errors": [
                {
                    "stage": "analysis",
                    "agent": "CompositionAnalyst",
                    "message": f"Failed to retrieve brand assets: {exc}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "recoverable": False,
                }
            ],
        }

    # --- 2. Validate product image quality ---
    quality_check = await validate_image_quality(state["product"].image)
    if not quality_check["valid"]:
        return {
            "current_stage": "failed",
            "errors": [
                {
                    "stage": "analysis",
                    "agent": "CompositionAnalyst",
                    "message": f"Image quality insufficient: {quality_check['reason']}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "recoverable": False,
                }
            ],
        }

    # --- 3. Build and invoke the LangChain composition chain ---
    chain, parser = build_composition_chain()

    product = state["product"]
    result = await chain.ainvoke({
        "product_name": product.name,
        "product_description": product.description or "",
        "product_category": product.category or "general",
        "brand_colors": str(brand_assets.get("color_palette", {})),
        "brand_styles": str(
            [r.get("style") for r in brand_assets.get("reference_images", [])]
        ),
        "format_instructions": parser.get_format_instructions(),
    })

    # --- 4. Convert to Composition domain objects ---
    compositions = [
        Composition(
            id=uuid4(),
            camera_angle=c.camera_angle,
            lighting_style=c.lighting_style,
            background=c.background,
            prop_suggestions=c.prop_suggestions,
            style_notes=c.style_notes,
        )
        for c in result.compositions
    ]

    return {
        "product_attributes": result.product_attributes,
        "compositions": compositions,
        "brand_assets": brand_assets,
        "current_stage": "generation",
    }
