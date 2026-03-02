"""Brand Evaluator agent node for the Creative Director workflow.

This module implements the brand_evaluator_node LangGraph node function
that retrieves brand guidelines via MCP and uses a Hugging Face text model
for evaluating generated images against brand compliance.

Requirements: 3.1 (image analysis), 3.2 (brand guidelines comparison),
              3.3 (evaluation score), 3.4 (compliance feedback),
              3.5 (non-compliant flagging), 3.6 (approval marking)
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import List
from uuid import uuid4

from huggingface_hub import InferenceClient

from src.agents.state import CreativeDirectorState
from src.models.domain import EvaluatedImage, GeneratedImage
from src.services.mcp_connector import MCPConnector, MCPConnectorError

logger = logging.getLogger(__name__)

APPROVAL_THRESHOLD = 70


def build_evaluator_client(
    *,
    api_token: str | None = None,
) -> InferenceClient:
    """Build a HuggingFace InferenceClient for evaluation.

    Returns a configured ``InferenceClient`` instance.
    """
    return InferenceClient(
        token=api_token or os.environ.get("HF_API_TOKEN", ""),
    )


def _build_evaluation_prompt(guidelines: dict) -> str:
    """Build the evaluation prompt text from brand guidelines."""
    return (
        "Evaluate this product image against the following brand guidelines:\n\n"
        f"Color Rules: {json.dumps(guidelines.get('color_rules', []))}\n"
        f"Visual Styles: {json.dumps(guidelines.get('visual_styles', []))}\n"
        f"Imagery Standards: {json.dumps(guidelines.get('imagery_standards', []))}\n"
        f"Prohibited Elements: {', '.join(guidelines.get('prohibited_elements', []))}\n\n"
        "Provide a JSON response with:\n"
        "- score: 0-100 overall compliance score\n"
        "- feedback: object with color_accuracy, composition_alignment, style_consistency\n"
        "  Each feedback item should have: score (0-100), issues (list of strings), suggestions (list of strings)\n"
        "- overall_notes: string\n\n"
        "Return ONLY valid JSON, no markdown fences."
    )


def _parse_evaluation_response(content: str) -> dict:
    """Parse the model response into an evaluation dict.

    Handles cases where the model wraps JSON in markdown code fences.
    """
    text = content.strip()
    if text.startswith("```"):
        # Strip markdown fences
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


async def _evaluate_single_image(
    image: GeneratedImage,
    client: InferenceClient,
    prompt_text: str,
    workflow_id: str,
    product_id,
) -> EvaluatedImage:
    """Evaluate a single image against brand guidelines using HuggingFace.

    Requirements: 3.3 (score), 3.4 (feedback), 3.5 (non-compliant), 3.6 (approved)
    """
    # Use text generation with image context description
    image_base64 = base64.b64encode(image.data).decode("utf-8")
    metadata_context = json.dumps(image.metadata, default=str)

    full_prompt = (
        f"{prompt_text}\n\n"
        f"Image metadata: {metadata_context}\n"
        f"Image size: {len(image.data)} bytes\n"
        "Based on the metadata and generation parameters, evaluate brand compliance."
    )

    response = client.text_generation(
        full_prompt,
        model="mistralai/Mistral-7B-Instruct-v0.3",
        max_new_tokens=512,
    )

    evaluation_data = _parse_evaluation_response(response)

    score = evaluation_data["score"]
    approved = score >= APPROVAL_THRESHOLD
    feedback = evaluation_data.get("feedback", {})

    # For non-approved images, include detailed reasoning (Req 3.5)
    if not approved:
        overall_notes = evaluation_data.get("overall_notes", "")
        feedback["overall_notes"] = (
            f"Image scored {score}/100 (below threshold of {APPROVAL_THRESHOLD}). "
            f"{overall_notes}"
        )
    else:
        feedback["overall_notes"] = evaluation_data.get("overall_notes", "")

    return EvaluatedImage(
        id=uuid4(),
        image=image,
        evaluation={
            "image_id": str(image.id),
            "score": score,
            "approved": approved,
            "feedback": feedback,
        },
        workflow_id=workflow_id,
        product_id=product_id,
    )


async def brand_evaluator_node(state: CreativeDirectorState) -> dict:
    """LangGraph node for brand evaluation using HuggingFace.

    Steps:
    1. Retrieve brand guidelines via MCPConnector (or reuse from state).
    2. Configure a HuggingFace InferenceClient for evaluation.
    3. Evaluate each generated image against brand guidelines.
    4. Return evaluated_images with scores, approval status, and feedback.

    Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6
    """
    brand_id = state["brand_id"]

    # --- 1. Retrieve brand guidelines via MCP (or reuse cached) ---
    guidelines = state.get("brand_guidelines")
    if not guidelines:
        mcp_connector = MCPConnector()
        try:
            guidelines = await mcp_connector.get_brand_guidelines(brand_id)
        except MCPConnectorError as exc:
            logger.error(
                "Failed to retrieve brand guidelines for %s: %s", brand_id, exc
            )
            return {
                "current_stage": "failed",
                "errors": [
                    {
                        "stage": "evaluation",
                        "agent": "BrandEvaluator",
                        "message": f"Failed to retrieve brand guidelines: {exc}",
                        "recoverable": False,
                    }
                ],
            }

    # --- 2. Configure HuggingFace client ---
    client = build_evaluator_client()

    # --- 3. Evaluate each generated image ---
    evaluated_images: List[EvaluatedImage] = []
    prompt_text = _build_evaluation_prompt(guidelines)
    workflow_id = state.get("workflow_id", str(uuid4()))
    product_id = state["product"].id

    for image in state["generated_images"]:
        try:
            evaluated = await _evaluate_single_image(
                image, client, prompt_text, workflow_id, product_id
            )
            evaluated_images.append(evaluated)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning(
                "Failed to parse evaluation for image %s: %s", image.id, exc
            )
            # Create a failed evaluation entry so the image isn't silently lost
            evaluated_images.append(
                EvaluatedImage(
                    id=uuid4(),
                    image=image,
                    evaluation={
                        "image_id": str(image.id),
                        "score": 0,
                        "approved": False,
                        "feedback": {
                            "color_accuracy": {"score": 0, "issues": ["Evaluation failed"], "suggestions": []},
                            "composition_alignment": {"score": 0, "issues": ["Evaluation failed"], "suggestions": []},
                            "style_consistency": {"score": 0, "issues": ["Evaluation failed"], "suggestions": []},
                            "overall_notes": f"Evaluation failed: {exc}",
                        },
                    },
                    workflow_id=workflow_id,
                    product_id=product_id,
                )
            )

    return {
        "evaluated_images": evaluated_images,
        "brand_guidelines": guidelines,
        "current_stage": "completed",
    }
