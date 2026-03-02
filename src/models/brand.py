"""Brand-related Pydantic models for AI Creative Director.

This module contains models for brand assets and guidelines retrieved
via MCP (Model Context Protocol) from the knowledge base.
"""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Logo(BaseModel):
    """Brand logo asset."""
    
    id: str
    url: str
    variant: Literal["primary", "secondary", "icon"]


class Font(BaseModel):
    """Brand font specification."""
    
    name: str
    weight: str
    usage: Literal["heading", "body", "accent"]


class ReferenceImage(BaseModel):
    """Reference image for brand style guidance."""
    
    id: str
    url: str
    style: str
    description: str


class ColorPalette(BaseModel):
    """Brand color palette specification."""
    
    primary: List[str] = Field(default_factory=list, description="Primary brand colors (hex)")
    secondary: List[str] = Field(default_factory=list, description="Secondary brand colors (hex)")
    accent: List[str] = Field(default_factory=list, description="Accent colors (hex)")
    neutral: List[str] = Field(default_factory=list, description="Neutral colors (hex)")


class BrandAssets(BaseModel):
    """Complete brand assets retrieved from MCP knowledge base."""
    
    brand_id: str
    logos: List[Logo] = Field(default_factory=list)
    color_palette: ColorPalette
    fonts: List[Font] = Field(default_factory=list)
    reference_images: List[ReferenceImage] = Field(default_factory=list)
    retrieved_at: datetime


class VisualStyle(BaseModel):
    """Visual style definition for brand guidelines."""
    
    name: str
    description: str
    examples: List[str] = Field(default_factory=list)


class ColorRule(BaseModel):
    """Color usage rule for brand guidelines."""
    
    context: str
    allowed_colors: List[str]
    ratio: Optional[str] = None


class TypographyRule(BaseModel):
    """Typography rule for brand guidelines."""
    
    element: str
    font: str
    size: str
    weight: str


class ImageryStandard(BaseModel):
    """Imagery standard for brand guidelines."""
    
    category: str
    requirements: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)


class BrandGuidelines(BaseModel):
    """Complete brand guidelines retrieved from MCP knowledge base."""
    
    brand_id: str
    visual_styles: List[VisualStyle] = Field(default_factory=list)
    color_rules: List[ColorRule] = Field(default_factory=list)
    typography_rules: List[TypographyRule] = Field(default_factory=list)
    imagery_standards: List[ImageryStandard] = Field(default_factory=list)
    prohibited_elements: List[str] = Field(default_factory=list)
