"""Unit tests for CatalogIQ semantic text and image search service."""

import numpy as np
import pytest
from PIL import Image

from catalogiq.errors import ValidationError
from catalogiq.models import ProductItem
from catalogiq.search import SearchService
from catalogiq.vector_store import FaissVectorStore


class _FakeEmbedder:
    def encode_text(self, text: str) -> np.ndarray:
        if "shoe" in text.lower():
            return np.array([0.0, 1.0, 0.0], dtype="float32")
        return np.array([1.0, 0.0, 0.0], dtype="float32")

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0], dtype="float32")


def _build_fixture_service() -> SearchService:
    store = FaissVectorStore()
    store.build(
        np.eye(3, dtype="float32"),
        ["101", "102", "999"],
    )
    catalog = {
        "101": ProductItem(
            product_id="101",
            title="Blue Men Shirt",
            gender="Men",
            master_category="Apparel",
        ),
        "102": ProductItem(
            product_id="102",
            title="Women Running Shoes",
            gender="Women",
            master_category="Footwear",
        ),
    }
    return SearchService(embedder=_FakeEmbedder(), vector_store=store, catalog=catalog)  # type: ignore[arg-type]


def test_search_by_text_and_filters():
    service = _build_fixture_service()

    results = service.search_by_text("running shoes", top_k=2)
    assert len(results) == 2
    assert results[0].product.product_id == "102"
    assert results[0].score == pytest.approx(1.0, rel=1e-5)

    filtered = service.search_by_text("shirt", top_k=2, gender="men", master_category="apparel")
    assert len(filtered) == 1
    assert filtered[0].product.product_id == "101"


def test_search_by_image_and_missing_metadata_fallback():
    service = _build_fixture_service()
    results = service.search_by_image(Image.new("RGB", (8, 8)), top_k=1)

    assert len(results) == 1
    assert results[0].product.product_id == "999"
    assert results[0].product.title == "Product 999"


def test_search_invalid_top_k():
    service = _build_fixture_service()
    with pytest.raises(ValidationError):
        service.search_by_text("shirt", top_k=0)
    with pytest.raises(ValidationError):
        service.search_by_image(Image.new("RGB", (4, 4)), top_k=0)
