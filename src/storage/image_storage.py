"""Async file storage service for images.

Supports local filesystem and S3 storage backends, with image format
conversion via Pillow.
"""

import io
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import aiofiles
import aiofiles.os
import aioboto3
from PIL import Image

from src.models.domain import GeneratedImage


class ImageStorage:
    """Async file storage service for images."""

    def __init__(self, config: dict):
        self.config = config
        self.s3_session = aioboto3.Session() if config["type"] == "s3" else None

    async def store(self, image: GeneratedImage, workflow_id: str) -> str:
        """Store image and return storage path."""
        filename = f"{workflow_id}/{image.id}.png"

        if self.config["type"] == "local":
            return await self._store_local(image.data, filename)
        else:
            return await self._store_s3(image.data, filename)

    async def retrieve(self, storage_path: str) -> bytes:
        """Retrieve image data from storage."""
        if self.config["type"] == "local":
            return await self._retrieve_local(storage_path)
        else:
            return await self._retrieve_s3(storage_path)

    async def _store_local(self, data: bytes, filename: str) -> str:
        """Store image to local filesystem."""
        full_path = Path(self.config["local_path"]) / filename
        await aiofiles.os.makedirs(str(full_path.parent), exist_ok=True)

        async with aiofiles.open(str(full_path), "wb") as f:
            await f.write(data)

        return str(full_path)

    async def _store_s3(self, data: bytes, filename: str) -> str:
        """Store image to S3."""
        key = f"images/{filename}"

        async with self.s3_session.client(
            "s3", region_name=self.config["s3_region"]
        ) as s3:
            await s3.put_object(
                Bucket=self.config["s3_bucket"],
                Key=key,
                Body=data,
                ContentType="image/png",
            )

        return f"s3://{self.config['s3_bucket']}/{key}"

    async def _retrieve_local(self, storage_path: str) -> bytes:
        """Retrieve image from local filesystem."""
        async with aiofiles.open(storage_path, "rb") as f:
            return await f.read()

    async def _retrieve_s3(self, storage_path: str) -> bytes:
        """Retrieve image from S3."""
        parsed = urlparse(storage_path)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")

        async with self.s3_session.client(
            "s3", region_name=self.config["s3_region"]
        ) as s3:
            response = await s3.get_object(Bucket=bucket, Key=key)
            return await response["Body"].read()

    async def _convert_format(self, image_data: bytes, format: str) -> bytes:
        """Convert image to specified format using Pillow."""
        img = Image.open(io.BytesIO(image_data))
        output = io.BytesIO()

        format_map = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}
        img.save(output, format=format_map[format])

        return output.getvalue()
