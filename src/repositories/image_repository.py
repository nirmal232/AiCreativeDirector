"""Repository for image record database operations."""

from typing import List, Optional, Tuple

from sqlalchemy import Integer, and_, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.domain import ImageFilters
from src.models.image_record import ImageRecord


class ImageRepository:
    """Repository for image record operations using SQLAlchemy."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, record: dict) -> ImageRecord:
        """Create a new image record."""
        image_record = ImageRecord(**record)
        self.db.add(image_record)
        await self.db.commit()
        await self.db.refresh(image_record)
        return image_record

    async def find_by_id(self, id: str) -> Optional[ImageRecord]:
        """Find image by ID."""
        stmt = select(ImageRecord).where(ImageRecord.id == id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def find_by_workflow_id(self, workflow_id: str) -> List[ImageRecord]:
        """Find all images for a workflow."""
        stmt = (
            select(ImageRecord)
            .where(ImageRecord.workflow_id == workflow_id)
            .order_by(ImageRecord.created_at)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def find_with_filters(
        self,
        filters: ImageFilters,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[ImageRecord], int]:
        """Find images with filters and pagination.

        Builds dynamic WHERE clauses based on which filters are provided.
        Returns a tuple of (records, total_count).
        """
        conditions = []

        if filters.product_id:
            conditions.append(ImageRecord.product_id == filters.product_id)
        if filters.min_score is not None:
            conditions.append(
                ImageRecord.evaluation["score"].astext.cast(Integer) >= filters.min_score
            )
        if filters.max_score is not None:
            conditions.append(
                ImageRecord.evaluation["score"].astext.cast(Integer) <= filters.max_score
            )
        if filters.start_date:
            conditions.append(ImageRecord.created_at >= filters.start_date)
        if filters.end_date:
            conditions.append(ImageRecord.created_at <= filters.end_date)
        if filters.approved_only:
            conditions.append(
                ImageRecord.evaluation["approved"].astext == "true"
            )

        # Count total matching records
        count_stmt = select(func.count(ImageRecord.id))
        if conditions:
            count_stmt = count_stmt.where(and_(*conditions))
        total_result = await self.db.execute(count_stmt)
        total = total_result.scalar()

        # Get paginated results sorted by score descending
        stmt = select(ImageRecord)
        if conditions:
            stmt = stmt.where(and_(*conditions))
        stmt = (
            stmt.order_by(
                desc(ImageRecord.evaluation["score"].astext.cast(Integer))
            )
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        result = await self.db.execute(stmt)
        return list(result.scalars().all()), total

    async def update_evaluation(self, id: str, evaluation: dict) -> None:
        """Update image evaluation results."""
        stmt = select(ImageRecord).where(ImageRecord.id == id)
        result = await self.db.execute(stmt)
        record = result.scalar_one_or_none()
        if record:
            record.evaluation = evaluation
            await self.db.commit()
