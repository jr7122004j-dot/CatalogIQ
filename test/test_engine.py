"""End-to-end unit tests for CatalogIQEngine facade."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from catalogiq.config import CatalogIQSettings
from catalogiq.engine import CatalogIQEngine


class _FakeEmbedder:
    def encode_image_paths(
        self, image_paths: list[Path], batch_size: int = 32
    ) -> tuple[np.ndarray, list[str]]:
        vectors = []
        valid = []
        for path in image_paths:
            if path.stem == "101":
                vectors.append([1.0, 0.0, 0.0])
            elif path.stem == "102":
                vectors.append([0.99, 0.141, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0])
            valid.append(str(path))
        arr = np.array(vectors, dtype="float32")
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        return arr, valid

    def encode_text(self, text: str) -> np.ndarray:
        if "watch" in text.lower():
            return np.array([0.0, 1.0, 0.0], dtype="float32")
        return np.array([1.0, 0.0, 0.0], dtype="float32")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.array(
            [[1.0, 0.0, 0.0] if "topwear" in t.lower() else [0.0, 1.0, 0.0] for t in texts],
            dtype="float32",
        )

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype="float32")


def test_engine_build_load_and_all_capabilities(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for pid in ("101", "102", "103"):
        Image.new("RGB", (8, 8)).save(images_dir / f"{pid}.jpg")

    csv_path = tmp_path / "styles.csv"
    csv_path.write_text(
        "id,gender,masterCategory,subCategory,articleType,baseColour,season,usage,productDisplayName\n"
        "101,Men,Apparel,Topwear,Shirts,Blue,Summer,Casual,Blue Shirt\n"
        "102,Men,Apparel,Topwear,Shirts,Blue,Summer,Casual,Blue Shirt Copy\n"
        "103,Men,Accessories,Watches,Watches,Silver,Winter,Casual,Silver Watch\n",
        encoding="utf-8",
    )

    settings = CatalogIQSettings(
        data_dir=tmp_path,
        images_dir=images_dir,
        styles_csv_path=csv_path,
        faiss_index_path=tmp_path / "faiss.index",
        embeddings_path=tmp_path / "embeddings.npy",
        image_paths_file=tmp_path / "image_paths.txt",
        default_top_k=2,
        duplicate_threshold=0.95,
    )

    engine = CatalogIQEngine(settings=settings, embedder=_FakeEmbedder())  # type: ignore[arg-type]
    count = engine.build_index()
    assert count == 3

    reloaded = CatalogIQEngine.from_settings(settings=settings)
    reloaded._search.embedder = _FakeEmbedder()  # type: ignore[assignment]
    reloaded._recommender.embedder = _FakeEmbedder()  # type: ignore[assignment]
    reloaded._classifier.embedder = _FakeEmbedder()  # type: ignore[assignment]

    text_hits = reloaded.search_text("shirt")
    assert text_hits[0].product.product_id == "101"

    img_hits = reloaded.search_image(Image.new("RGB", (4, 4)))
    assert img_hits[0].product.product_id == "101"

    similar = reloaded.recommend_similar("101")
    assert similar[0].product.product_id == "102"

    comp = reloaded.recommend_complementary("101", per_category=1)
    assert any(g.target_category == "Watches" for g in comp)

    dupes = reloaded.find_duplicates()
    assert len(dupes) == 1
    assert {e.product.product_id for e in dupes[0].entries} == {"101", "102"}

    pred = reloaded.classify_image(Image.new("RGB", (4, 4)), top_k=2)
    assert pred.sub_category == "Topwear"
    assert pytest.approx(pred.confidence, rel=1e-3) == pred.confidence
