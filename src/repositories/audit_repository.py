"""Repository for audit record database operations."""

from typing import List

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.audit_record import AuditRecord


class AuditRepository:
    """Repository for audit record operations using SQLAlchemy."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, record: dict) -> AuditRecord:
        """Create a new audit record."""
        audit_record = AuditRecord(**record)
        self.db.add(audit_record)
        await self.db.commit()
        await self.db.refresh(audit_record)
        return audit_record

    async def find_by_workflow_id(self, workflow_id: str) -> List[AuditRecord]:
        """Find all audit records for a workflow."""
        stmt = (
            select(AuditRecord)
            .where(AuditRecord.workflow_id == workflow_id)
            .order_by(AuditRecord.timestamp)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def find_by_action(self, action: str) -> List[AuditRecord]:
        """Find audit records by action type."""
        stmt = (
            select(AuditRecord)
            .where(AuditRecord.action == action)
            .order_by(desc(AuditRecord.timestamp))
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
