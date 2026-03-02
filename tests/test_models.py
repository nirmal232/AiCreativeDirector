"""Smoke tests for domain models, enums, brand models, and ORM models."""

from datetime import datetime
from uuid import uuid4

from src.models.enums import CameraAngle, LightingStyle, ExportFormat, WorkflowStage
from src.models.domain import (
    Product,
    Composition,
    GeneratedImage,
    EvaluatedImage,
    Dimensions,
    ProductAttributes,
    BackgroundRecommendation,
    FeedbackItem,
    ComplianceFeedback,
    EvaluationResult,
    ImageMetadata,
    WorkflowError,
    GenerationError,
    WorkflowResult,
    WorkflowStatus,
    ImageFilters,
)
from src.models.brand import (
    Logo,
    Font,
    ReferenceImage,
    ColorPalette,
    BrandAssets,
    VisualStyle,
    ColorRule,
    TypographyRule,
    ImageryStandard,
    BrandGuidelines,
)
from src.models.database import Base
from src.models.image_record import ImageRecord
from src.models.audit_record import AuditRecord
from src.models.brand_cache import BrandAssetCache


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------

class TestEnums:
    def test_camera_angle_values(self):
        assert CameraAngle.EYE_LEVEL == "eye-level"
        assert CameraAngle.BIRDS_EYE == "birds-eye"
        assert len(CameraAngle) == 7

    def test_lighting_style_values(self):
        assert LightingStyle.NATURAL == "natural"
        assert LightingStyle.RIM_LIGHT == "rim-light"
        assert len(LightingStyle) == 6

    def test_export_format_values(self):
        assert ExportFormat.PNG == "png"
        assert ExportFormat.JPEG == "jpeg"
        assert ExportFormat.WEBP == "webp"
        assert len(ExportFormat) == 3

    def test_workflow_stage_values(self):
        assert WorkflowStage.ANALYSIS == "analysis"
        assert WorkflowStage.COMPLETED == "completed"
        assert WorkflowStage.FAILED == "failed"
        assert len(WorkflowStage) == 5


# ---------------------------------------------------------------------------
# Domain dataclass tests
# ---------------------------------------------------------------------------

class TestDomainDataclasses:
    def test_product_creation(self):
        p = Product(id=uuid4(), image=b"fake", name="Widget")
        assert p.name == "Widget"
        assert p.description is None
        assert p.category is None

    def test_composition_creation(self):
        c = Composition(
            id=uuid4(),
            camera_angle="eye-level",
            lighting_style="natural",
            background={"type": "solid", "color": "#fff"},
        )
        assert c.prop_suggestions == []
        assert c.style_notes == ""

    def test_generated_image_creation(self):
        gi = GeneratedImage(id=uuid4(), data=b"\x89PNG", metadata={"provider": "huggingface"})
        assert gi.metadata["provider"] == "huggingface"

    def test_evaluated_image_creation(self):
        gi = GeneratedImage(id=uuid4(), data=b"\x89PNG", metadata={})
        ei = EvaluatedImage(
            id=uuid4(),
            image=gi,
            evaluation={"score": 85, "approved": True},
            workflow_id=uuid4(),
            product_id=uuid4(),
        )
        assert ei.evaluation["score"] == 85


# ---------------------------------------------------------------------------
# Domain Pydantic model tests
# ---------------------------------------------------------------------------

class TestDomainPydanticModels:
    def test_dimensions(self):
        d = Dimensions(width=10.0, height=5.0, depth=3.0)
        assert d.width == 10.0

    def test_product_attributes(self):
        pa = ProductAttributes(
            category="electronics",
            color_palette=["#000", "#fff"],
            dimensions=Dimensions(width=10, height=5, depth=3),
            key_features=["wireless", "noise-canceling"],
        )
        assert pa.category == "electronics"
        assert len(pa.key_features) == 2

    def test_feedback_item_score_bounds(self):
        fi = FeedbackItem(score=0, issues=[], suggestions=[])
        assert fi.score == 0
        fi2 = FeedbackItem(score=100, issues=["x"], suggestions=["y"])
        assert fi2.score == 100

    def test_compliance_feedback(self):
        item = FeedbackItem(score=80, issues=[], suggestions=[])
        cf = ComplianceFeedback(
            color_accuracy=item,
            composition_alignment=item,
            style_consistency=item,
            overall_notes="Good",
        )
        assert cf.overall_notes == "Good"

    def test_evaluation_result(self):
        item = FeedbackItem(score=80, issues=[], suggestions=[])
        er = EvaluationResult(
            image_id=uuid4(),
            score=80,
            approved=True,
            feedback=ComplianceFeedback(
                color_accuracy=item,
                composition_alignment=item,
                style_consistency=item,
                overall_notes="OK",
            ),
        )
        assert er.approved is True

    def test_workflow_result(self):
        wr = WorkflowResult(
            workflow_id="abc-123",
            status="completed",
            images=[],
            errors=[],
        )
        assert wr.status == "completed"

    def test_workflow_status(self):
        now = datetime.utcnow()
        ws = WorkflowStatus(
            workflow_id="abc",
            stage="analysis",
            progress=25,
            current_agent="CompositionAnalyst",
            started_at=now,
            updated_at=now,
        )
        assert ws.progress == 25

    def test_image_filters_defaults(self):
        f = ImageFilters()
        assert f.min_score is None
        assert f.approved_only is False


# ---------------------------------------------------------------------------
# Brand model tests
# ---------------------------------------------------------------------------

class TestBrandModels:
    def test_color_palette(self):
        cp = ColorPalette(primary=["#ff0000"], secondary=["#00ff00"])
        assert len(cp.primary) == 1
        assert cp.accent == []

    def test_brand_assets(self):
        ba = BrandAssets(
            brand_id="brand-1",
            color_palette=ColorPalette(),
            retrieved_at=datetime.utcnow(),
        )
        assert ba.logos == []
        assert ba.fonts == []

    def test_brand_guidelines(self):
        bg = BrandGuidelines(brand_id="brand-1")
        assert bg.visual_styles == []
        assert bg.prohibited_elements == []

    def test_logo(self):
        logo = Logo(id="l1", url="https://example.com/logo.png", variant="primary")
        assert logo.variant == "primary"

    def test_font(self):
        font = Font(name="Roboto", weight="400", usage="body")
        assert font.name == "Roboto"


# ---------------------------------------------------------------------------
# ORM model table registration tests
# ---------------------------------------------------------------------------

class TestORMModels:
    def test_image_record_table_registered(self):
        assert "image_records" in Base.metadata.tables

    def test_audit_record_table_registered(self):
        assert "audit_records" in Base.metadata.tables

    def test_brand_asset_cache_table_registered(self):
        assert "brand_asset_cache" in Base.metadata.tables

    def test_image_record_columns(self):
        cols = {c.name for c in ImageRecord.__table__.columns}
        assert "id" in cols
        assert "workflow_id" in cols
        assert "product_id" in cols
        assert "provider" in cols
        assert "storage_path" in cols

    def test_audit_record_columns(self):
        cols = {c.name for c in AuditRecord.__table__.columns}
        assert "id" in cols
        assert "workflow_id" in cols
        assert "action" in cols
        assert "agent" in cols

    def test_brand_cache_columns(self):
        cols = {c.name for c in BrandAssetCache.__table__.columns}
        assert "brand_id" in cols
        assert "cache_type" in cols
        assert "data" in cols
        assert "expires_at" in cols
