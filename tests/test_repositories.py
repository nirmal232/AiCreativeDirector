"""Unit tests for ImageRepository and AuditRepository."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from src.models.audit_record import AuditRecord
from src.models.domain import ImageFilters
from src.models.image_record import ImageRecord
from src.repositories.audit_repository import AuditRepository
from src.repositories.image_repository import ImageRepository


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_session():
    """Create a mock AsyncSession with common async methods."""
    session = AsyncMock()
    session.add = MagicMock()
    return session


def _make_image_record(**overrides):
    """Create a sample ImageRecord-like object."""
    defaults = {
        "id": uuid4(),
        "workflow_id": uuid4(),
        "product_id": uuid4(),
        "composition_id": uuid4(),
        "provider": "huggingface",
        "storage_path": "/images/test.png",
        "generation_metadata": {"prompt": "test"},
        "evaluation": {"score": 85, "approved": True},
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
    }
    defaults.update(overrides)
    record = MagicMock(spec=ImageRecord)
    for k, v in defaults.items():
        setattr(record, k, v)
    return record


def _make_audit_record(**overrides):
    """Create a sample AuditRecord-like object."""
    defaults = {
        "id": uuid4(),
        "workflow_id": uuid4(),
        "action": "image_generated",
        "agent": "ImageGenerator",
        "details": {"provider": "huggingface"},
        "timestamp": datetime.utcnow(),
    }
    defaults.update(overrides)
    record = MagicMock(spec=AuditRecord)
    for k, v in defaults.items():
        setattr(record, k, v)
    return record


# ---------------------------------------------------------------------------
# ImageRepository tests
# ---------------------------------------------------------------------------


class TestImageRepositoryCreate:
    async def test_create_adds_and_commits(self):
        session = _make_mock_session()
        repo = ImageRepository(session)

        record_data = {
            "id": uuid4(),
            "workflow_id": uuid4(),
            "product_id": uuid4(),
            "composition_id": uuid4(),
            "provider": "huggingface",
            "storage_path": "/images/test.png",
            "generation_metadata": {},
        }

        result = await repo.create(record_data)

        session.add.assert_called_once()
        session.commit.assert_awaited_once()
        session.refresh.assert_awaited_once()


class TestImageRepositoryFindById:
    async def test_find_by_id_returns_record(self):
        session = _make_mock_session()
        expected = _make_image_record()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = expected
        session.execute.return_value = mock_result

        repo = ImageRepository(session)
        result = await repo.find_by_id(str(expected.id))

        assert result == expected
        session.execute.assert_awaited_once()

    async def test_find_by_id_returns_none_when_not_found(self):
        session = _make_mock_session()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        session.execute.return_value = mock_result

        repo = ImageRepository(session)
        result = await repo.find_by_id(str(uuid4()))

        assert result is None


class TestImageRepositoryFindByWorkflowId:
    async def test_find_by_workflow_id_returns_list(self):
        session = _make_mock_session()
        records = [_make_image_record(), _make_image_record()]

        mock_scalars = MagicMock()
        mock_scalars.all.return_value = records
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        session.execute.return_value = mock_result

        repo = ImageRepository(session)
        result = await repo.find_by_workflow_id(str(uuid4()))

        assert len(result) == 2
        session.execute.assert_awaited_once()


class TestImageRepositoryFindWithFilters:
    async def test_find_with_no_filters(self):
        session = _make_mock_session()
        records = [_make_image_record()]

        # First call: count query
        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 1

        # Second call: data query
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = records
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value = mock_scalars

        session.execute.side_effect = [mock_count_result, mock_data_result]

        repo = ImageRepository(session)
        result, total = await repo.find_with_filters(ImageFilters())

        assert total == 1
        assert len(result) == 1
        assert session.execute.await_count == 2

    async def test_find_with_product_id_filter(self):
        session = _make_mock_session()
        pid = str(uuid4())

        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 0
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = []
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value = mock_scalars

        session.execute.side_effect = [mock_count_result, mock_data_result]

        repo = ImageRepository(session)
        filters = ImageFilters(product_id=pid)
        result, total = await repo.find_with_filters(filters)

        assert total == 0
        assert result == []

    async def test_find_with_score_range_filter(self):
        session = _make_mock_session()

        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 3
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [_make_image_record() for _ in range(3)]
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value = mock_scalars

        session.execute.side_effect = [mock_count_result, mock_data_result]

        repo = ImageRepository(session)
        filters = ImageFilters(min_score=70, max_score=90)
        result, total = await repo.find_with_filters(filters)

        assert total == 3
        assert len(result) == 3

    async def test_find_with_approved_only_filter(self):
        session = _make_mock_session()

        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 2
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [_make_image_record(), _make_image_record()]
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value = mock_scalars

        session.execute.side_effect = [mock_count_result, mock_data_result]

        repo = ImageRepository(session)
        filters = ImageFilters(approved_only=True)
        result, total = await repo.find_with_filters(filters)

        assert total == 2
        assert len(result) == 2

    async def test_pagination_parameters(self):
        session = _make_mock_session()

        mock_count_result = MagicMock()
        mock_count_result.scalar.return_value = 50
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [_make_image_record() for _ in range(10)]
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value = mock_scalars

        session.execute.side_effect = [mock_count_result, mock_data_result]

        repo = ImageRepository(session)
        result, total = await repo.find_with_filters(ImageFilters(), page=3, page_size=10)

        assert total == 50
        assert len(result) == 10


class TestImageRepositoryUpdateEvaluation:
    async def test_update_evaluation_commits(self):
        session = _make_mock_session()
        record = _make_image_record()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = record
        session.execute.return_value = mock_result

        repo = ImageRepository(session)
        new_eval = {"score": 92, "approved": True}
        await repo.update_evaluation(str(record.id), new_eval)

        assert record.evaluation == new_eval
        session.commit.assert_awaited_once()

    async def test_update_evaluation_no_op_when_not_found(self):
        session = _make_mock_session()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        session.execute.return_value = mock_result

        repo = ImageRepository(session)
        await repo.update_evaluation(str(uuid4()), {"score": 50})

        session.commit.assert_not_awaited()


# ---------------------------------------------------------------------------
# AuditRepository tests
# ---------------------------------------------------------------------------


class TestAuditRepositoryCreate:
    async def test_create_adds_and_commits(self):
        session = _make_mock_session()
        repo = AuditRepository(session)

        record_data = {
            "id": uuid4(),
            "workflow_id": uuid4(),
            "action": "product_submitted",
            "agent": "CreativeDirector",
            "details": {"product_name": "Widget"},
        }

        result = await repo.create(record_data)

        session.add.assert_called_once()
        session.commit.assert_awaited_once()
        session.refresh.assert_awaited_once()


class TestAuditRepositoryFindByWorkflowId:
    async def test_find_by_workflow_id_returns_list(self):
        session = _make_mock_session()
        records = [_make_audit_record(), _make_audit_record()]

        mock_scalars = MagicMock()
        mock_scalars.all.return_value = records
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        session.execute.return_value = mock_result

        repo = AuditRepository(session)
        result = await repo.find_by_workflow_id(str(uuid4()))

        assert len(result) == 2
        session.execute.assert_awaited_once()

    async def test_find_by_workflow_id_returns_empty_list(self):
        session = _make_mock_session()

        mock_scalars = MagicMock()
        mock_scalars.all.return_value = []
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        session.execute.return_value = mock_result

        repo = AuditRepository(session)
        result = await repo.find_by_workflow_id(str(uuid4()))

        assert result == []


class TestAuditRepositoryFindByAction:
    async def test_find_by_action_returns_matching_records(self):
        session = _make_mock_session()
        records = [_make_audit_record(action="image_generated")]

        mock_scalars = MagicMock()
        mock_scalars.all.return_value = records
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        session.execute.return_value = mock_result

        repo = AuditRepository(session)
        result = await repo.find_by_action("image_generated")

        assert len(result) == 1
        assert result[0].action == "image_generated"
        session.execute.assert_awaited_once()

    async def test_find_by_action_returns_empty_for_unknown_action(self):
        session = _make_mock_session()

        mock_scalars = MagicMock()
        mock_scalars.all.return_value = []
        mock_result = MagicMock()
        mock_result.scalars.return_value = mock_scalars
        session.execute.return_value = mock_result

        repo = AuditRepository(session)
        result = await repo.find_by_action("nonexistent_action")

        assert result == []
