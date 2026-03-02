"""Image Generator agent tools for the Creative Director workflow.

This module implements LangChain tools for image generation using
Hugging Face Inference API, plus a helper to build text prompts
from Composition and Product domain objects.

Requirements: 2.2 (Image generation), 2.3 (Provider integration)
"""

from __future__ import annotations

import base64
import io
import logging
import os
from dataclasses import asdict
from datetime import datetime
from uuid import uuid4

from huggingface_hub import InferenceClient
from langchain_core.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import get_storage_config
from src.models.domain import Composition, GeneratedImage, Product
from src.storage.image_storage import ImageStorage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LangChain tools
# ---------------------------------------------------------------------------


@tool
async def hf_generate(
    prompt: str,
    model: str = "black-forest-labs/FLUX.1-schnell",
    style: str | None = None,
) -> dict:
    """Generate an image using Hugging Face Inference API."""
    full_prompt = f"{prompt} {style}" if style else prompt
    client = InferenceClient(token=os.environ.get("HF_API_TOKEN"))
    image = client.text_to_image(full_prompt, model=model)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    return {"data": base64.b64encode(image_bytes).decode(), "provider": "huggingface"}


# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), reraise=True)
async def generate_with_retry(tool_func, **kwargs) -> dict:
    """Wrapper for retry with exponential backoff.

    Calls *tool_func* (a LangChain tool) via ``ainvoke`` and retries up to
    3 times on any exception using exponential backoff (1 s → 2 s → …, max 10 s).
    After all retries are exhausted the exception is re-raised.

    Requirements: 2.5
    """
    return await tool_func.ainvoke(kwargs)



# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_prompt_from_composition(composition: Composition, product: Product) -> str:
    """Build a detailed text prompt from a Composition and Product.

    Combines product information (name, description, category) with
    composition parameters (camera angle, lighting, background, props,
    style notes) into a single string suitable for image-generation APIs.
    """
    parts: list[str] = [f"Professional product photography of {product.name}."]

    if product.description:
        parts.append(f"Product description: {product.description}.")

    if product.category:
        parts.append(f"Category: {product.category}.")

    parts.append(f"Camera angle: {composition.camera_angle}.")
    parts.append(f"Lighting: {composition.lighting_style}.")

    bg_desc = (
        composition.background.get("description", "neutral")
        if isinstance(composition.background, dict)
        else "neutral"
    )
    parts.append(f"Background: {bg_desc}.")

    if composition.prop_suggestions:
        parts.append(f"Props: {', '.join(composition.prop_suggestions)}.")

    if composition.style_notes:
        parts.append(f"Style notes: {composition.style_notes}.")

    parts.append("High quality, commercial photography, 8k resolution.")

    return "\n".join(parts)

# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


async def image_generator_node(state: dict) -> dict:
    """LangGraph node for image generation using LangChain tools.

    For each composition, generates 4 image variations using Hugging Face.
    Stores each image to file storage with metadata. Logs generation errors
    with provider, error code, message, and retry attempts.

    Requirements: 2.1, 2.4, 2.6, 2.7
    """
    generated_images: list[GeneratedImage] = []
    generation_errors: list[dict] = []

    storage = ImageStorage(get_storage_config())

    for composition in state["compositions"]:
        prompt = build_prompt_from_composition(composition, state["product"])

        for i in range(4):
            try:
                result = await generate_with_retry(
                    hf_generate,
                    prompt=f"{prompt} (variation {i + 1})",
                )

                image = GeneratedImage(
                    id=uuid4(),
                    data=base64.b64decode(result["data"]),
                    metadata={
                        "composition": asdict(composition),
                        "product_id": str(state["product"].id),
                        "provider": result["provider"],
                        "generated_at": datetime.utcnow().isoformat(),
                        "prompt_used": prompt,
                    },
                )

                # Store image to file storage
                storage_path = await storage.store(image, state["workflow_id"])
                image.metadata["storage_path"] = storage_path

                generated_images.append(image)

            except Exception as e:
                error_detail = {
                    "provider": "huggingface",
                    "error_code": getattr(e, "code", "UNKNOWN"),
                    "message": str(e),
                    "retry_attempts": 3,
                    "final_failure": True,
                }
                generation_errors.append(error_detail)
                logger.error(
                    "Image generation failed: provider=%s error_code=%s message=%s retry_attempts=%d",
                    error_detail["provider"],
                    error_detail["error_code"],
                    error_detail["message"],
                    error_detail["retry_attempts"],
                )

    return {
        "generated_images": generated_images,
        "generation_errors": generation_errors,
        "current_stage": "evaluation" if generated_images else "failed",
    }
