"""Standalone example: generate a product image using Hugging Face.

Usage:
    python examples/generate_image.py --prompt "A luxury watch on a marble surface, dramatic lighting"
    python examples/generate_image.py --model "stabilityai/stable-diffusion-xl-base-1.0" --prompt "A red sneaker"
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


async def generate_with_hf(prompt: str, model: str) -> bytes:
    """Generate an image using HuggingFace Inference API."""
    from huggingface_hub import InferenceClient

    api_token = os.environ.get("HF_API_TOKEN")
    if not api_token:
        print("Error: HF_API_TOKEN not set in .env")
        print("Get a free token at: https://huggingface.co/settings/tokens")
        sys.exit(1)

    print(f"Generating with HuggingFace ({model})...")
    client = InferenceClient(token=api_token)
    image = client.text_to_image(prompt, model=model)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


async def main():
    parser = argparse.ArgumentParser(description="Generate a product image")
    parser.add_argument(
        "--model",
        default="black-forest-labs/FLUX.1-schnell",
        help="HuggingFace model to use (default: FLUX.1-schnell)",
    )
    parser.add_argument(
        "--prompt",
        default="A premium wireless headphone on a clean white background, studio lighting, commercial photography, 8k resolution",
        help="Text prompt for image generation",
    )
    parser.add_argument(
        "--output",
        default="examples/output.png",
        help="Output file path (default: examples/output.png)",
    )
    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"Prompt: {args.prompt}")
    print()

    image_bytes = await generate_with_hf(args.prompt, args.model)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(image_bytes)

    print(f"Image saved to: {output_path} ({len(image_bytes)} bytes)")


if __name__ == "__main__":
    asyncio.run(main())
