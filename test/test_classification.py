"""Unit tests for CatalogIQ zero-shot hierarchical product classifier."""

import numpy as np
import pytest
from PIL import Image

from catalogiq.classification import ZeroShotClassifier
from catalogiq.errors import ValidationError


class _FakeEmbedder:
    def __init__(self) -> None:
        self.encode_texts_calls = 0

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.encode_texts_calls += 1
        vectors = []
        for text in texts:
            if "shoes" in text.lower():
                vectors.append([1.0, 0.0, 0.0])
            elif "watches" in text.lower():
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.array(vectors, dtype="float32")

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype="float32")


def test_zero_shot_classify_and_label_caching():
    embedder = _FakeEmbedder()
    taxonomy = [
        ("Men", "Footwear", "Shoes"),
        ("Men", "Accessories", "Watches"),
        ("Women", "Apparel", "Dresses"),
    ]
    classifier = ZeroShotClassifier(
        embedder=embedder,  # type: ignore[arg-type]
        taxonomy=taxonomy,
        temperature=10.0,
    )

    img = Image.new("RGB", (8, 8))
    pred1 = classifier.classify(img, top_k=2)
    pred2 = classifier.classify(img, top_k=2)

    assert pred1.hierarchy == "Men > Footwear > Shoes"
    assert pred1.confidence > 0.9
    assert len(pred1.alternatives) == 2
    assert pred2.hierarchy == pred1.hierarchy
    assert embedder.encode_texts_calls == 1


def test_zero_shot_classifier_validation():
    embedder = _FakeEmbedder()
    with pytest.raises(ValidationError):
        ZeroShotClassifier(embedder=embedder, taxonomy=[])  # type: ignore[arg-type]

    classifier = ZeroShotClassifier(embedder=embedder)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        classifier.classify(Image.new("RGB", (4, 4)), top_k=0)
