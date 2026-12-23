"""Unit tests for CatalogIQ errors, logging, configuration, and domain models."""

import logging

import pytest
from pydantic import ValidationError as PydanticValidationError

from catalogiq.config import CatalogIQSettings, get_settings
from catalogiq.errors import (
    CatalogDataError,
    CatalogIQError,
    ConfigurationError,
    EmbeddingError,
    ValidationError,
    VectorStoreError,
)
from catalogiq.logging_config import configure_logging, get_logger
from catalogiq.models import (
    ClassificationPrediction,
    DuplicateCluster,
    DuplicateEntry,
    ProductItem,
    RecommendationGroup,
    SearchResult,
)


def test_exception_hierarchy():
    for exc_cls in (
        ConfigurationError,
        CatalogDataError,
        EmbeddingError,
        VectorStoreError,
        ValidationError,
    ):
        err = exc_cls("boom")
        assert isinstance(err, CatalogIQError)
        assert isinstance(err, Exception)


def test_configure_logging_idempotent():
    logger = logging.getLogger("catalogiq")
    logger.handlers.clear()

    first = configure_logging("DEBUG")
    second = configure_logging("INFO")

    assert first is second
    assert len(first.handlers) == 1
    assert first.level == logging.INFO
    assert get_logger("catalogiq.test").name == "catalogiq.test"


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("CATALOGIQ_DEFAULT_TOP_K", "12")
    monkeypatch.setenv("CATALOGIQ_CLIP_MODEL_NAME", "ViT-B-16")
    settings = CatalogIQSettings()
    assert settings.default_top_k == 12
    assert settings.clip_model_name == "ViT-B-16"


def test_settings_ensure_data_paths(tmp_path):
    csv_path = tmp_path / "styles.csv"
    images_dir = tmp_path / "images"

    settings = CatalogIQSettings(styles_csv_path=csv_path, images_dir=images_dir)
    with pytest.raises(ConfigurationError):
        settings.ensure_data_paths()

    csv_path.write_text("id,gender\n1,Men\n", encoding="utf-8")
    images_dir.mkdir()
    settings.ensure_data_paths()


def test_get_settings_cached():
    get_settings.cache_clear()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_domain_models_valid_and_bounds():
    product = ProductItem(product_id="1001", title="Blue Shirt", gender="Men")
    result = SearchResult(product=product, score=0.91)
    rec = RecommendationGroup(target_category="Watches", items=[result])
    cluster = DuplicateCluster(
        cluster_id=1,
        entries=[DuplicateEntry(product=product, similarity=0.98, action="KEEP")],
    )
    pred = ClassificationPrediction(
        gender="Men",
        master_category="Apparel",
        sub_category="Shirts",
        confidence=0.87,
        hierarchy="Men > Apparel > Shirts",
    )

    assert rec.items[0].product.product_id == "1001"
    assert cluster.entries[0].action == "KEEP"
    assert pred.hierarchy == "Men > Apparel > Shirts"

    with pytest.raises(PydanticValidationError):
        SearchResult(product=product, score=1.5)
