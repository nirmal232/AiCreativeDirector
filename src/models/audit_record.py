"""SQLAlchemy model for audit records."""

import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime
from sqlalchemy.dialects.postgresql import UUID, JSONB

from src.models.database import Base


class AuditRecord(Base):
    """SQLAlchemy model for audit trail records.
    
    Maintains a complete audit trail of all generation requests,
    agent actions, and evaluation results for compliance and debugging.
    """
    __tablename__ = "audit_records"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # Workflow context
    workflow_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    
    # Action details
    action = Column(String(50), nullable=False, index=True)  # e.g., "product_submitted", "image_generated"
    agent = Column(String(100), nullable=False)  # e.g., "CompositionAnalyst", "ImageGenerator"
    details = Column(JSONB, nullable=False, default=dict)  # Action-specific details
    
    # Timestamp
    timestamp = Column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        index=True
    )
    
    def __repr__(self) -> str:
        return (
            f"<AuditRecord(id={self.id}, workflow_id={self.workflow_id}, "
            f"action={self.action}, agent={self.agent})>"
        )
