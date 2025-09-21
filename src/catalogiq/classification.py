"""Zero-shot hierarchical product classification using CLIP vision-language alignment."""

from typing import cast

import numpy as np
from PIL import Image

from catalogiq.embeddings import CLIPEmbedder
from catalogiq.errors import ValidationError
from catalogiq.logging_config import get_logger
from catalogiq.models import ClassificationPrediction

logger = get_logger(__name__)

TaxonomyEntry = tuple[str, str, str]

DEFAULT_TAXONOMY: list[TaxonomyEntry] = [
    ("Men", "Apparel", "Topwear"),
    ("Men", "Apparel", "Shirts"),
    ("Men", "Apparel", "Tshirts"),
    ("Men", "Apparel", "Bottomwear"),
    ("Men", "Apparel", "Jeans"),
    ("Men", "Apparel", "Track Pants"),
    ("Men", "Apparel", "Kurtas"),
    ("Men", "Footwear", "Shoes"),
    ("Men", "Footwear", "Casual Shoes"),
    ("Men", "Footwear", "Formal Shoes"),
    ("Men", "Footwear", "Sports Shoes"),
    ("Men", "Accessories", "Watches"),
    ("Men", "Accessories", "Belts"),
    ("Men", "Accessories", "Wallets"),
    ("Men", "Accessories", "Bags"),
    ("Women", "Apparel", "Topwear"),
    ("Women", "Apparel", "Tops"),
    ("Women", "Apparel", "Dresses"),
    ("Women", "Apparel", "Kurtis"),
    ("Women", "Apparel", "Sarees"),
    ("Women", "Footwear", "Shoes"),
    ("Women", "Footwear", "Sandals"),
    ("Women", "Accessories", "Bags"),
    ("Women", "Accessories", "Watches"),
    ("Women", "Accessories", "Jewellery"),
    ("Unisex", "Footwear", "Sports Shoes"),
    ("Unisex", "Accessories", "Sunglasses"),
    ("Unisex", "Accessories", "Caps"),
    ("Unisex", "Accessories", "Socks"),
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return cast(np.ndarray, (exp / np.sum(exp)).astype("float32"))


class ZeroShotClassifier:
    """Classifies product images into a 3-level hierarchy without labeled training data."""

    def __init__(
        self,
        embedder: CLIPEmbedder,
        taxonomy: list[TaxonomyEntry] | None = None,
        temperature: float = 100.0,
    ) -> None:
        self.embedder = embedder
        self.taxonomy: list[TaxonomyEntry] = (
            list(DEFAULT_TAXONOMY) if taxonomy is None else taxonomy
        )
        if not self.taxonomy:
            raise ValidationError("Taxonomy must contain at least one category.")
        self.temperature = temperature
        self._label_embeddings: np.ndarray | None = None

    def _get_label_embeddings(self) -> np.ndarray:
        """Encode and cache CLIP text prompts for all taxonomy entries."""
        if self._label_embeddings is None:
            prompts = [
                f"a product photo of {gender} {sub_cat} in {master_cat}"
                for gender, master_cat, sub_cat in self.taxonomy
            ]
            self._label_embeddings = self.embedder.encode_texts(prompts)
        return self._label_embeddings

    def classify(self, image: Image.Image, top_k: int = 3) -> ClassificationPrediction:
        """Predict the 3-level hierarchy and confidence scores for a product image."""
        if top_k < 1:
            raise ValidationError("top_k must be at least 1.")

        image_vec = self.embedder.encode_image(image)
        label_matrix = self._get_label_embeddings()

        logits = (label_matrix @ image_vec) * self.temperature
        probs = _softmax(logits)

        ranked_indices = np.argsort(probs)[::-1]
        best_idx = int(ranked_indices[0])
        gender, master_cat, sub_cat = self.taxonomy[best_idx]
        best_conf = max(0.0, min(1.0, float(probs[best_idx])))

        alternatives = [
            (
                f"{self.taxonomy[int(idx)][0]} > "
                f"{self.taxonomy[int(idx)][1]} > "
                f"{self.taxonomy[int(idx)][2]}",
                max(0.0, min(1.0, float(probs[int(idx)]))),
            )
            for idx in ranked_indices[:top_k]
        ]

        logger.debug(
            "Classified image as %s > %s > %s (%.2f)",
            gender,
            master_cat,
            sub_cat,
            best_conf,
        )
        return ClassificationPrediction(
            gender=gender,
            master_category=master_cat,
            sub_category=sub_cat,
            confidence=best_conf,
            hierarchy=f"{gender} > {master_cat} > {sub_cat}",
            alternatives=alternatives,
        )
