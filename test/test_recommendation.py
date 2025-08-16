"""Unit tests for CatalogIQ similar and complementary recommendation service."""

import numpy as np
import pytest

from catalogiq.errors import CatalogDataError, ValidationError
from catalogiq.models import ProductItem
from catalogiq.recommendation import RecommendationService
from catalogiq.vector_store import FaissVectorStore


class _FakeEmbedder:
    def encode_text(self, text: str) -> np.ndarray:
        lower = text.lower()
        if "bottomwear" in lower:
            return np.array([0.0, 1.0, 0.0], dtype="float32")
        if "watches" in lower:
            return np.array([0.0, 0.0, 1.0], dtype="float32")
        return np.array([1.0, 0.0, 0.0], dtype="float32")


def _build_fixture_service() -> RecommendationService:
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype="float32",
    )
    store = FaissVectorStore()
    store.build(vectors, ["1", "2", "3", "4"])
    catalog = {
        "1": ProductItem(
            product_id="1",
            title="Blue Shirt",
            gender="Men",
            sub_category="Topwear",
            usage="Casual",
        ),
        "2": ProductItem(
            product_id="2",
            title="Navy Shirt",
            gender="Men",
            sub_category="Topwear",
            usage="Casual",
        ),
        "3": ProductItem(
            product_id="3",
            title="Denim Jeans",
            gender="Men",
            sub_category="Bottomwear",
            usage="Casual",
        ),
        "4": ProductItem(
            product_id="4",
            title="Silver Watch",
            gender="Men",
            sub_category="Watches",
            usage="Casual",
        ),
    }
    return RecommendationService(
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        vector_store=store,
        catalog=catalog,
    )


def test_recommend_similar_excludes_self():
    service = _build_fixture_service()
    results = service.recommend_similar("1", top_k=2)

    assert len(results) == 2
    assert all(r.product.product_id != "1" for r in results)
    assert results[0].product.product_id == "2"


def test_recommend_complementary_groups():
    service = _build_fixture_service()
    groups = service.recommend_complementary("1", per_category=2)

    categories = {g.target_category: g.items for g in groups}
    assert "Bottomwear" in categories
    assert categories["Bottomwear"][0].product.product_id == "3"
    assert "Watches" in categories
    assert categories["Watches"][0].product.product_id == "4"


def test_recommendation_errors():
    service = _build_fixture_service()
    with pytest.raises(CatalogDataError):
        service.recommend_similar("unknown")
    with pytest.raises(ValidationError):
        service.recommend_similar("1", top_k=0)
    with pytest.raises(ValidationError):
        service.recommend_complementary("1", per_category=0)
