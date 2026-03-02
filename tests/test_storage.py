"""Unit tests for ImageStorage service."""

import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from PIL import Image

from src.models.domain import GeneratedImage
from src.storage.image_storage import ImageStorage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png_bytes(width: int = 4, height: int = 4) -> bytes:
    """Create a minimal valid PNG image as bytes."""
    img = Image.new("RGB", (width, height), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _local_config(tmp_path: Path) -> dict:
    return {
        "type": "local",
        "local_path": str(tmp_path),
        "s3_bucket": None,
        "s3_region": None,
    }


def _s3_config() -> dict:
    return {
        "type": "s3",
        "local_path": None,
        "s3_bucket": "test-bucket",
        "s3_region": "us-east-1",
    }


# ---------------------------------------------------------------------------
# Local storage tests
# ---------------------------------------------------------------------------


class TestLocalStore:
    async def test_store_creates_file_and_returns_path(self, tmp_path):
        config = _local_config(tmp_path)
        storage = ImageStorage(config)
        image_data = _make_png_bytes()
        image = GeneratedImage(id=uuid4(), data=image_data, metadata={})
        workflow_id = "wf-123"

        path = await storage.store(image, workflow_id)

        assert Path(path).exists()
        assert Path(path).read_bytes() == image_data

    async def test_store_creates_subdirectory(self, tmp_path):
        config = _local_config(tmp_path)
        storage = ImageStorage(config)
        image = GeneratedImage(id=uuid4(), data=_make_png_bytes(), metadata={})

        path = await storage.store(image, "deep/nested/workflow")

        assert Path(path).exists()


class TestLocalRetrieve:
    async def test_retrieve_returns_stored_data(self, tmp_path):
        config = _local_config(tmp_path)
        storage = ImageStorage(config)
        image_data = _make_png_bytes()
        image = GeneratedImage(id=uuid4(), data=image_data, metadata={})

        path = await storage.store(image, "wf-round-trip")
        retrieved = await storage.retrieve(path)

        assert retrieved == image_data


class TestLocalRoundTrip:
    async def test_store_then_retrieve_preserves_data(self, tmp_path):
        config = _local_config(tmp_path)
        storage = ImageStorage(config)
        original = _make_png_bytes(8, 8)
        image = GeneratedImage(id=uuid4(), data=original, metadata={"key": "val"})

        path = await storage.store(image, "wf-rt")
        result = await storage.retrieve(path)

        assert result == original


# ---------------------------------------------------------------------------
# S3 storage tests (mocked)
# ---------------------------------------------------------------------------


class TestS3Store:
    async def test_store_calls_put_object(self):
        config = _s3_config()
        storage = ImageStorage(config)
        image_data = _make_png_bytes()
        image = GeneratedImage(id=uuid4(), data=image_data, metadata={})

        mock_s3 = AsyncMock()
        mock_client_cm = AsyncMock()
        mock_client_cm.__aenter__ = AsyncMock(return_value=mock_s3)
        mock_client_cm.__aexit__ = AsyncMock(return_value=False)

        with patch.object(storage.s3_session, "client", return_value=mock_client_cm):
            path = await storage.store(image, "wf-s3")

        assert path.startswith("s3://test-bucket/images/")
        mock_s3.put_object.assert_awaited_once()
        call_kwargs = mock_s3.put_object.call_args.kwargs
        assert call_kwargs["Bucket"] == "test-bucket"
        assert call_kwargs["Body"] == image_data
        assert call_kwargs["ContentType"] == "image/png"


class TestS3Retrieve:
    async def test_retrieve_calls_get_object(self):
        config = _s3_config()
        storage = ImageStorage(config)
        expected_data = _make_png_bytes()

        mock_body = AsyncMock()
        mock_body.read = AsyncMock(return_value=expected_data)
        mock_s3 = AsyncMock()
        mock_s3.get_object = AsyncMock(return_value={"Body": mock_body})

        mock_client_cm = AsyncMock()
        mock_client_cm.__aenter__ = AsyncMock(return_value=mock_s3)
        mock_client_cm.__aexit__ = AsyncMock(return_value=False)

        with patch.object(storage.s3_session, "client", return_value=mock_client_cm):
            result = await storage.retrieve("s3://test-bucket/images/wf-s3/abc.png")

        assert result == expected_data
        mock_s3.get_object.assert_awaited_once_with(
            Bucket="test-bucket", Key="images/wf-s3/abc.png"
        )


# ---------------------------------------------------------------------------
# Format conversion tests
# ---------------------------------------------------------------------------


class TestConvertFormat:
    async def test_convert_to_jpeg(self):
        storage = ImageStorage(_local_config(Path("/tmp")))
        png_data = _make_png_bytes()

        jpeg_data = await storage._convert_format(png_data, "jpeg")

        img = Image.open(io.BytesIO(jpeg_data))
        assert img.format == "JPEG"

    async def test_convert_to_webp(self):
        storage = ImageStorage(_local_config(Path("/tmp")))
        png_data = _make_png_bytes()

        webp_data = await storage._convert_format(png_data, "webp")

        img = Image.open(io.BytesIO(webp_data))
        assert img.format == "WEBP"

    async def test_convert_to_png(self):
        storage = ImageStorage(_local_config(Path("/tmp")))
        png_data = _make_png_bytes()

        result = await storage._convert_format(png_data, "png")

        img = Image.open(io.BytesIO(result))
        assert img.format == "PNG"

    async def test_convert_preserves_dimensions(self):
        storage = ImageStorage(_local_config(Path("/tmp")))
        png_data = _make_png_bytes(16, 32)

        for fmt in ("png", "jpeg", "webp"):
            converted = await storage._convert_format(png_data, fmt)
            img = Image.open(io.BytesIO(converted))
            assert img.size == (16, 32), f"Dimensions changed for {fmt}"
