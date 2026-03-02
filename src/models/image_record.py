"""SQLAlchemy model for image records."""

import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB

from src.models.database import Base


class ImageRecord(Base):
    """SQLAlchemy model for storing generated image records.
    
    Stores metadata about generated images including workflow context,
    storage location, generation parameters, and evaluation results.
    """
    __tablename__ = "image_records"
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # Workflow and product context
    workflow_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    product_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    composition_id = Column(UUID(as_uuid=True), nullable=False)
    
    # Generation details
    provider = Column(String(50), nullable=False)  # e.g., "huggingface"
    storage_path = Column(String, nullable=False)  # Path to stored image file
    
    # Metadata and evaluation
    generation_metadata = Column(JSONB, nullable=False)  # Generation parameters, timestamps, etc.
    evaluation = Column(JSONB, nullable=True)  # Evaluation results from Brand Evaluator
    
    # Timestamps
    created_at = Column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        index=True
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )
    
    __table_args__ = (
        # Index for filtering by evaluation score
        Index(
            "idx_image_records_evaluation_score",
            evaluation["score"].astext,
            postgresql_using="btree"
        ),
    )
    
    def __repr__(self) -> str:
        return (
            f"<ImageRecord(id={self.id}, workflow_id={self.workflow_id}, "
            f"provider={self.provider})>"
        )
