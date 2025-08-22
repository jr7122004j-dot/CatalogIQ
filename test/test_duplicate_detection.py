"""Unit tests for CatalogIQ visual duplicate detection and deduplication."""

import numpy as np
import pytest

from catalogiq.duplicate_detection import DuplicateDetector
from catalogiq.errors import ValidationError, VectorStoreError
from catalogiq.models import ProductItem
from catalogiq.vector_store import FaissVectorStore


def test_find_duplicate_clusters_and_summary():
    v1 = np.array([1.0, 0.0, 0.0], dtype="float32")
    v2 = np.array([0.98, 0.199, 0.0], dtype="float32")
    v2 = v2 / np.linalg.norm(v2)
    v3 = np.array([0.0, 0.0, 1.0], dtype="float32")

    store = FaissVectorStore()
    store.build(np.vstack([v1, v2, v3]), ["10", "11", "12"])
    catalog = {
        "10": ProductItem(product_id="10", title="Red Polo A"),
        "11": ProductItem(product_id="11", title="Red Polo B"),
        "12": ProductItem(product_id="12", title="Black Watch"),
    }

    detector = DuplicateDetector(vector_store=store, catalog=catalog)
    clusters = detector.find_duplicate_clusters(threshold=0.95)

    assert len(clusters) == 1
    actions = [(e.product.product_id, e.action) for e in clusters[0].entries]
    assert actions == [("10", "KEEP"), ("11", "REMOVE")]

    summary = DuplicateDetector.summarize_plan(clusters)
    assert summary == {"total_clusters": 1, "items_to_keep": 1, "items_to_remove": 1}


def test_duplicate_detector_errors():
    empty_store = FaissVectorStore()
    detector = DuplicateDetector(vector_store=empty_store, catalog={})

    with pytest.raises(VectorStoreError):
        detector.find_duplicate_clusters()

    with pytest.raises(ValidationError):
        detector.find_duplicate_clusters(threshold=0.2)

    store = FaissVectorStore()
    store.build(np.eye(3, dtype="float32"), ["1", "2", "3"])
    detector2 = DuplicateDetector(vector_store=store, catalog={})
    with pytest.raises(ValidationError):
        detector2.find_duplicate_clusters(max_items=1)
