"""Creative Director end-to-end demo.

Runs the full LangGraph workflow pipeline:
  1. Composition Analyst — generates composition suggestions
  2. Image Generator — creates images using HuggingFace (free tier)
  3. Brand Evaluator — scores images against brand guidelines
  4. Finalize — ranks results by score

Since this demo avoids requiring OpenAI/Postgres/MCP, it patches:
  - Composition analysis (uses a mock LLM response)
  - Brand evaluation (uses a mock vision model response)
  - MCP connector (returns fake brand assets/guidelines)
  - Image generation (uses HuggingFace FLUX.1-schnell)

Usage:
    python examples/creative_director_demo.py
    python examples/creative_director_demo.py --prompt "A luxury watch on marble"
    python examples/creative_director_demo.py --product-name "Wireless Earbuds" --category "electronics"
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.state import CreativeDirectorState
from src.agents.workflow import build_workflow_graph
from src.models.domain import Composition, EvaluatedImage, GeneratedImage, Product


# ---------------------------------------------------------------------------
# HuggingFace image generation (the real part)
# ---------------------------------------------------------------------------

def generate_image_hf(prompt: str) -> bytes:
    """Generate an image using HuggingFace Inference API."""
    from huggingface_hub import InferenceClient

    token = os.environ.get("HF_API_TOKEN")
    if not token:
        print("Error: HF_API_TOKEN not set in .env")
        sys.exit(1)

    client = InferenceClient(token=token)
    image = client.text_to_image(prompt, model="black-forest-labs/FLUX.1-schnell")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Mock composition analyst node (replaces the real one that needs OpenAI)
# ---------------------------------------------------------------------------

async def mock_composition_analyst_node(state: dict) -> dict:
    """Generate compositions without calling OpenAI."""
    product = state["product"]
    print(f"\n[Composition Analyst] Analyzing product: {product.name}")
    print(f"  Category: {product.category or 'general'}")
    print(f"  Description: {product.description or 'N/A'}")

    compositions = [
        Composition(
            id=uuid4(),
            camera_angle="eye-level",
            lighting_style="soft studio",
            background={"type": "solid", "color": "#F5F5F5", "description": "Clean white studio background"},
            prop_suggestions=["subtle shadow", "reflection surface"],
            style_notes="Minimalist commercial style, focus on product details",
        ),
        Composition(
            id=uuid4(),
            camera_angle="45-degree",
            lighting_style="dramatic",
            background={"type": "textured", "color": "#2C2C2C", "description": "Dark marble surface with moody lighting"},
            prop_suggestions=["marble slab", "ambient light strips"],
            style_notes="Premium luxury feel, high contrast",
        ),
        Composition(
            id=uuid4(),
            camera_angle="overhead",
            lighting_style="natural",
            background={"type": "lifestyle", "description": "Wooden desk with plants and books"},
            prop_suggestions=["succulent plant", "notebook", "coffee cup"],
            style_notes="Lifestyle flat-lay, warm and inviting",
        ),
    ]

    for i, c in enumerate(compositions, 1):
        print(f"  Composition {i}: {c.camera_angle} / {c.lighting_style} / {c.background.get('description', '')}")

    return {
        "product_attributes": {
            "category": product.category or "general",
            "color_palette": ["#000000", "#FFFFFF", "#C0C0C0"],
            "key_features": ["premium", "modern"],
        },
        "compositions": compositions,
        "brand_assets": {"color_palette": {"primary": "#000000"}},
        "current_stage": "generation",
    }


# ---------------------------------------------------------------------------
# HuggingFace-powered image generator node (replaces Gemini/DALL-E)
# ---------------------------------------------------------------------------


async def hf_image_generator_node(state: dict) -> dict:
    """Generate images using HuggingFace instead of Gemini/DALL-E.

    Generates 1 image per composition (instead of 4) to stay within free tier limits.
    """
    from src.agents.image_generator import build_prompt_from_composition

    generated_images: list[GeneratedImage] = []
    generation_errors: list[dict] = []

    print(f"\n[Image Generator] Generating images for {len(state['compositions'])} compositions...")

    for i, composition in enumerate(state["compositions"], 1):
        prompt = build_prompt_from_composition(composition, state["product"])
        short_prompt = prompt[:120] + "..." if len(prompt) > 120 else prompt
        print(f"  Composition {i}: {short_prompt}")

        try:
            print(f"    Calling HuggingFace FLUX.1-schnell...")
            image_bytes = generate_image_hf(prompt)

            image = GeneratedImage(
                id=uuid4(),
                data=image_bytes,
                metadata={
                    "composition": asdict(composition),
                    "product_id": str(state["product"].id),
                    "provider": "huggingface",
                    "generated_at": datetime.utcnow().isoformat(),
                    "prompt_used": prompt,
                },
            )
            generated_images.append(image)
            print(f"    Generated {len(image_bytes)} bytes")

        except Exception as e:
            print(f"    Failed: {e}")
            generation_errors.append({
                "provider": "huggingface",
                "error_code": "GENERATION_ERROR",
                "message": str(e),
                "retry_attempts": 1,
                "final_failure": True,
            })

    print(f"\n  Total images generated: {len(generated_images)}")
    return {
        "generated_images": generated_images,
        "generation_errors": generation_errors,
        "current_stage": "evaluation" if generated_images else "failed",
    }


# ---------------------------------------------------------------------------
# Mock brand evaluator node (replaces the real one that needs OpenAI Vision)
# ---------------------------------------------------------------------------

async def mock_brand_evaluator_node(state: dict) -> dict:
    """Evaluate images with mock scores (no OpenAI Vision needed)."""
    print(f"\n[Brand Evaluator] Evaluating {len(state['generated_images'])} images...")

    evaluated_images: list[EvaluatedImage] = []
    workflow_id = state.get("workflow_id", str(uuid4()))
    product_id = state["product"].id

    for i, image in enumerate(state["generated_images"], 1):
        # Simulate realistic-ish scores
        score = random.randint(55, 95)
        approved = score >= 70

        evaluation = {
            "image_id": str(image.id),
            "score": score,
            "approved": approved,
            "feedback": {
                "color_accuracy": {
                    "score": random.randint(60, 95),
                    "issues": [] if score > 75 else ["Slight color shift from brand palette"],
                    "suggestions": ["Consider warmer tones"] if score < 80 else [],
                },
                "composition_alignment": {
                    "score": random.randint(65, 98),
                    "issues": [],
                    "suggestions": [],
                },
                "style_consistency": {
                    "score": random.randint(55, 92),
                    "issues": [] if score > 70 else ["Background doesn't fully match brand style"],
                    "suggestions": [],
                },
                "overall_notes": f"Image {'approved' if approved else 'needs revision'} with score {score}/100",
            },
        }

        status_icon = "✓" if approved else "✗"
        print(f"  Image {i} [{status_icon}]: score={score}, approved={approved}")

        evaluated_images.append(
            EvaluatedImage(
                id=uuid4(),
                image=image,
                evaluation=evaluation,
                workflow_id=workflow_id,
                product_id=product_id,
            )
        )

    return {
        "evaluated_images": evaluated_images,
        "brand_guidelines": {"color_rules": [], "visual_styles": []},
        "current_stage": "completed",
    }


# ---------------------------------------------------------------------------
# Build the demo workflow (swap in our custom nodes)
# ---------------------------------------------------------------------------

def build_demo_workflow():
    """Build a LangGraph workflow with HF image gen and mock LLM nodes."""
    from langgraph.graph import END, StateGraph
    from src.agents.workflow import finalize_results_node, route_after_analysis, route_after_generation

    workflow = StateGraph(CreativeDirectorState)

    # Use our custom nodes
    workflow.add_node("composition_analyst", mock_composition_analyst_node)
    workflow.add_node("image_generator", hf_image_generator_node)
    workflow.add_node("brand_evaluator", mock_brand_evaluator_node)
    workflow.add_node("finalize_results", finalize_results_node)

    # Same edges as production
    workflow.add_edge("__start__", "composition_analyst")
    workflow.add_conditional_edges("composition_analyst", route_after_analysis)
    workflow.add_conditional_edges("image_generator", route_after_generation)
    workflow.add_edge("brand_evaluator", "finalize_results")
    workflow.add_edge("finalize_results", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# Create a dummy product image (1x1 white pixel PNG)
# ---------------------------------------------------------------------------

def create_dummy_product_image() -> bytes:
    """Create a minimal valid PNG for the product image field."""
    from PIL import Image as PILImage
    img = PILImage.new("RGB", (200, 200), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description="Creative Director end-to-end demo")
    parser.add_argument("--product-name", default="Premium Wireless Headphones")
    parser.add_argument("--description", default=None, help="Product description (auto-generated from product name if omitted)")
    parser.add_argument("--category", default="electronics")
    parser.add_argument("--output-dir", default="examples/demo_output")
    args = parser.parse_args()

    print("=" * 60)
    print("  AI Creative Director — End-to-End Demo")
    print("=" * 60)

    # Create product
    product = Product(
        id=uuid4(),
        image=create_dummy_product_image(),
        name=args.product_name,
        description=args.description,
        category=args.category,
    )

    workflow_id = str(uuid4())
    initial_state = {
        "product": product,
        "brand_id": "demo-brand-001",
        "workflow_id": workflow_id,
        "current_stage": "analysis",
        "compositions": [],
        "generated_images": [],
        "generation_errors": [],
        "evaluated_images": [],
        "errors": [],
    }

    print(f"\nWorkflow ID: {workflow_id}")
    print(f"Product: {product.name}")
    print(f"Category: {product.category}")

    # Build and run the workflow
    app = build_demo_workflow()
    print("\n" + "-" * 60)
    print("Running LangGraph workflow pipeline...")
    print("-" * 60)

    final_state = await app.ainvoke(initial_state)

    # Results
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)

    status = final_state.get("current_stage", "unknown")
    evaluated = final_state.get("evaluated_images", [])
    errors = final_state.get("generation_errors", [])

    # Deduplicate (finalize_results re-adds sorted images via the `add` reducer)
    seen_ids = set()
    unique_evaluated = []
    for ev in evaluated:
        if ev.evaluation.get("image_id") not in seen_ids:
            seen_ids.add(ev.evaluation.get("image_id"))
            unique_evaluated.append(ev)
    evaluated = sorted(unique_evaluated, key=lambda x: x.evaluation.get("score", 0), reverse=True)

    print(f"\nStatus: {status}")
    print(f"Images generated: {len(final_state.get('generated_images', []))}")
    print(f"Images evaluated: {len(evaluated)}")
    print(f"Generation errors: {len(errors)}")

    # Save images
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRanked images (by evaluation score):")
    for i, ev_img in enumerate(evaluated, 1):
        score = ev_img.evaluation.get("score", 0)
        approved = ev_img.evaluation.get("approved", False)
        status_str = "APPROVED" if approved else "NEEDS REVISION"
        print(f"  {i}. Score: {score}/100 — {status_str}")

        # Save the image
        img_path = output_dir / f"image_{i}_score{score}.png"
        img_path.write_bytes(ev_img.image.data)
        print(f"     Saved: {img_path}")

        feedback = ev_img.evaluation.get("feedback", {})
        notes = feedback.get("overall_notes", "")
        if notes:
            print(f"     Notes: {notes}")

    print(f"\nAll output saved to: {output_dir}/")
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
