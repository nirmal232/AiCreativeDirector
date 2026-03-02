"""Creative Director service – orchestrates the AI Creative Director workflow.

This module provides the main service class that coordinates product
submission, workflow status tracking, checkpoint recovery, and image
export through the LangGraph-based multi-agent pipeline.
"""

from __future__ import annotations

import io
from typing import Any, Optional
from uuid import uuid4

from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.workflow import create_workflow
from src.config import get_settings, get_storage_config
from src.models.domain import Product, WorkflowResult, WorkflowStatus
from src.repositories.audit_repository import AuditRepository
from src.repositories.image_repository import ImageRepository
from src.storage.image_storage import ImageStorage


class CreativeDirector:
    """Main service coordinating the AI Creative Director workflow.

    Accepts an ``AsyncSession`` and lazily initialises the LangGraph
    compiled application on first use.
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.image_repository = ImageRepository(db)
        self.audit_repository = AuditRepository(db)
        self._app: Any | None = None

    # ------------------------------------------------------------------
    # Lazy LangGraph app initialisation (Task 16.1)
    # ------------------------------------------------------------------

    async def _get_app(self) -> Any:
        """Lazy initialisation of the compiled LangGraph workflow.

        The app is created once and cached for the lifetime of this
        service instance.  Uses ``create_workflow`` from the workflow
        module, passing the database URL from application settings.
        """
        if self._app is None:
            try:
                settings = get_settings()
                db_url: str | None = settings.database_url
            except Exception:
                db_url = None
            self._app = await create_workflow(database_url=db_url)
        return self._app

    # ------------------------------------------------------------------
    # Submit product (Task 16.2)
    # ------------------------------------------------------------------

    async def submit_product(
        self,
        product: Product,
        brand_id: str,
    ) -> WorkflowResult:
        """Initiate the complete workflow for a product.

        Creates the initial LangGraph state and invokes the compiled
        workflow.  Returns a :class:`WorkflowResult` with images sorted
        by evaluation score (descending) and any errors collected during
        execution.
        """
        app = await self._get_app()
        workflow_id = str(uuid4())
        config = {"configurable": {"thread_id": workflow_id}}

        initial_state = {
            "product": product,
            "brand_id": brand_id,
            "workflow_id": workflow_id,
            "current_stage": "analysis",
            "compositions": [],
            "generated_images": [],
            "generation_errors": [],
            "evaluated_images": [],
            "errors": [],
        }

        final_state = await app.ainvoke(initial_state, config)

        evaluated_images = final_state.get("evaluated_images", [])
        sorted_images = sorted(
            evaluated_images,
            key=lambda x: x.evaluation.get("score", 0)
            if isinstance(x.evaluation, dict)
            else 0,
            reverse=True,
        )

        return WorkflowResult(
            workflow_id=workflow_id,
            status=self._determine_status(final_state),
            images=[
                img.evaluation if isinstance(img.evaluation, dict) else {}
                for img in sorted_images
            ],
            errors=final_state.get("errors", []),
        )

    # ------------------------------------------------------------------
    # Workflow status (Task 16.3)
    # ------------------------------------------------------------------

    async def get_workflow_status(
        self, workflow_id: str
    ) -> Optional[WorkflowStatus]:
        """Retrieve the current status of a workflow from the checkpointer.

        Returns ``None`` when the workflow cannot be found.
        """
        app = await self._get_app()
        config = {"configurable": {"thread_id": workflow_id}}

        state = await app.aget_state(config)
        if state is None or not state.values:
            return None

        current_stage = state.values.get("current_stage", "unknown")

        return WorkflowStatus(
            workflow_id=workflow_id,
            stage=current_stage,
            progress=self._calculate_progress(current_stage),
            current_agent=self._get_current_agent(current_stage),
            started_at=state.created_at,
            updated_at=state.created_at,  # LangGraph may not expose updated_at separately
        )

    # ------------------------------------------------------------------
    # Resume workflow (Task 16.4)
    # ------------------------------------------------------------------

    async def resume_workflow(
        self,
        workflow_id: str,
        force_restart: bool = False,
    ) -> WorkflowResult:
        """Resume a failed workflow from its last checkpoint.

        When *force_restart* is ``True`` the workflow is re-run from
        scratch using the original product and brand_id stored in the
        checkpoint.  Otherwise the workflow continues from the last
        persisted state.
        """
        app = await self._get_app()
        config = {"configurable": {"thread_id": workflow_id}}

        state = await app.aget_state(config)
        if state is None or not state.values:
            raise FileNotFoundError(f"Workflow {workflow_id} not found")

        if force_restart:
            return await self.submit_product(
                state.values["product"],
                state.values["brand_id"],
            )

        # Continue from last checkpoint
        final_state = await app.ainvoke(None, config)

        evaluated_images = final_state.get("evaluated_images", [])
        sorted_images = sorted(
            evaluated_images,
            key=lambda x: x.evaluation.get("score", 0)
            if isinstance(x.evaluation, dict)
            else 0,
            reverse=True,
        )

        return WorkflowResult(
            workflow_id=workflow_id,
            status=self._determine_status(final_state),
            images=[
                img.evaluation if isinstance(img.evaluation, dict) else {}
                for img in sorted_images
            ],
            errors=final_state.get("errors", []),
        )

    # ------------------------------------------------------------------
    # Export image (Task 16.5)
    # ------------------------------------------------------------------

    async def export_image(self, image_id: str, format: str) -> bytes:
        """Export an approved image in the requested format.

        Only images whose evaluation marks them as approved (score >= 70)
        can be exported.  Supported formats: ``png``, ``jpeg``, ``webp``.

        Raises
        ------
        FileNotFoundError
            If the image record does not exist.
        ValueError
            If the image is not approved or the format is unsupported.
        """
        image_record = await self.image_repository.find_by_id(image_id)
        if image_record is None:
            raise FileNotFoundError(f"Image {image_id} not found")

        if not image_record.evaluation or not image_record.evaluation.get("approved"):
            raise ValueError("Only approved images can be exported")

        storage = ImageStorage(get_storage_config())
        image_data = await storage.retrieve(image_record.storage_path)

        return await self._convert_format(image_data, format)

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    @staticmethod
    def _determine_status(state: dict) -> str:
        """Determine workflow status from the final state dict."""
        if state.get("current_stage") == "failed":
            return "failed"
        if state.get("generation_errors") and state.get("evaluated_images"):
            return "partial_failure"
        return "completed"

    @staticmethod
    def _calculate_progress(stage: str | None) -> int:
        """Map a workflow stage to a progress percentage."""
        progress_map = {
            "analysis": 25,
            "generation": 50,
            "evaluation": 75,
            "completed": 100,
            "failed": 0,
        }
        return progress_map.get(stage or "", 0)

    @staticmethod
    def _get_current_agent(stage: str | None) -> str:
        """Map a workflow stage to the active agent name."""
        agent_map = {
            "analysis": "CompositionAnalyst",
            "generation": "ImageGenerator",
            "evaluation": "BrandEvaluator",
            "completed": "None",
            "failed": "None",
        }
        return agent_map.get(stage or "", "Unknown")

    @staticmethod
    async def _convert_format(image_data: bytes, format: str) -> bytes:
        """Convert raw image bytes to the requested format using Pillow."""
        format_map = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}
        pil_format = format_map.get(format)
        if pil_format is None:
            raise ValueError(f"Unsupported export format: {format}")

        img = Image.open(io.BytesIO(image_data))
        # JPEG doesn't support alpha – convert RGBA to RGB
        if pil_format == "JPEG" and img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        output = io.BytesIO()
        img.save(output, format=pil_format)
        return output.getvalue()
