"""Unit tests for CatalogIQ FAISS vector store."""

import numpy as np
import pytest

from catalogiq.errors import ValidationError, VectorStoreError
from catalogiq.vector_store import FaissVectorStore


def test_build_and_search_returns_best_match():
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
        ],
        dtype="float32",
    )
    store = FaissVectorStore()
    store.build(vectors, ["101", "102", "103"])

    results = store.search(np.array([0.0, 1.0, 0.0, 0.0], dtype="float32"), top_k=2)
    assert len(results) == 2
    assert results[0][0] == "102"
    assert results[0][1] == pytest.approx(1.0, rel=1e-5)
    assert results[1][0] == "103"


def test_save_and_load_round_trip(tmp_path):
    vectors = np.eye(3, dtype="float32")
    store = FaissVectorStore()
    store.build(vectors, ["10", "20", "30"])

    index_path = tmp_path / "faiss.index"
    paths_file = tmp_path / "image_paths.txt"
    emb_path = tmp_path / "embeddings.npy"
    store.save(index_path, paths_file, emb_path)

    loaded = FaissVectorStore.load(index_path, paths_file, emb_path)
    assert loaded.size == 3
    assert loaded.product_ids == ["10", "20", "30"]
    assert loaded.embeddings is not None
    assert loaded.embeddings.shape == (3, 3)

    hits = loaded.search(np.array([0.0, 0.0, 1.0], dtype="float32"), top_k=1)
    assert hits[0][0] == "30"


def test_vector_store_validation_and_errors(tmp_path):
    store = FaissVectorStore()
    with pytest.raises(VectorStoreError):
        store.search(np.array([1.0, 0.0], dtype="float32"))

    with pytest.raises(ValidationError):
        store.build(np.zeros((2, 3), dtype="float32"), ["only_one"])

    store.build(np.eye(2, dtype="float32"), ["1", "2"])
    with pytest.raises(ValidationError):
        store.search(np.array([1.0, 0.0], dtype="float32"), top_k=0)

    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(tmp_path / "missing.index", tmp_path / "missing.txt")

    index_path = tmp_path / "faiss.index"
    paths_file = tmp_path / "paths.txt"
    store.save(index_path, paths_file)
    paths_file.write_text("1\n", encoding="utf-8")
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(index_path, paths_file)
