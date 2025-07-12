"""Pydantic domain models for CatalogIQ products, search, recommendations, and analytics."""

from typing import Literal

from pydantic import BaseModel, Field


class ProductItem(BaseModel):
    """Represents a single product in the catalog."""

    product_id: str
    title: str = ""
    gender: str = "Unisex"
    master_category: str = ""
    sub_category: str = ""
    article_type: str = ""
    base_colour: str = ""
    season: str = ""
    usage: str = ""
    image_path: str | None = None


class SearchResult(BaseModel):
    """A catalog product paired with its cosine similarity score."""

    product: ProductItem
    score: float = Field(ge=-1.0, le=1.0)


class RecommendationGroup(BaseModel):
    """Complementary product recommendations grouped by target category."""

    target_category: str
    items: list[SearchResult] = Field(default_factory=list)


class DuplicateEntry(BaseModel):
    """A product entry within a duplicate cluster with a deduplication action."""

    product: ProductItem
    similarity: float = Field(ge=0.0, le=1.0)
    action: Literal["KEEP", "REMOVE"]


class DuplicateCluster(BaseModel):
    """Group of visually near-identical catalog products."""

    cluster_id: int = Field(ge=1)
    entries: list[DuplicateEntry] = Field(default_factory=list)


class ClassificationPrediction(BaseModel):
    """Zero-shot 3-level hierarchical classification output for a product image."""

    gender: str
    master_category: str
    sub_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    hierarchy: str
    alternatives: list[tuple[str, float]] = Field(default_factory=list)
