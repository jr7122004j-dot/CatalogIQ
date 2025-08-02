"""FAISS vector store for building, persisting, loading, and querying embeddings."""

from pathlib import Path
from typing import cast

import faiss
import numpy as np

from catalogiq.errors import ValidationError, VectorStoreError
from catalogiq.logging_config import get_logger

logger = get_logger(__name__)


def _extract_product_id(line: str) -> str:
    """Extract a product ID from either a bare ID or an image path line."""
    cleaned = line.strip()
    if not cleaned:
        return ""
    return Path(cleaned).stem


class FaissVectorStore:
    """Manages a FAISS IndexFlatIP vector index aligned with catalog product IDs."""

    def __init__(
        self,
        index: faiss.Index | None = None,
        product_ids: list[str] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.index = index
        self.product_ids: list[str] = product_ids or []
        self.embeddings = embeddings

    @property
    def size(self) -> int:
        """Return the number of indexed products."""
        return len(self.product_ids)

    def build(self, embeddings: np.ndarray, product_ids: list[str]) -> None:
        """Build a new FAISS IndexFlatIP from L2-normalized embeddings."""
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValidationError("Embeddings must be a non-empty 2D array.")
        if len(product_ids) != embeddings.shape[0]:
            raise ValidationError(
                f"Mismatch between embeddings ({embeddings.shape[0]}) "
                f"and product IDs ({len(product_ids)})."
            )

        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self.index = index
        self.product_ids = list(product_ids)
        self.embeddings = vectors
        logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d)", len(product_ids), dim)

    def save(
        self,
        index_path: Path,
        paths_file: Path,
        embeddings_path: Path | None = None,
    ) -> None:
        """Persist FAISS index, product ID mapping, and optional embeddings array."""
        if self.index is None:
            raise VectorStoreError("Cannot save an empty vector store.")

        index_path.parent.mkdir(parents=True, exist_ok=True)
        paths_file.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))
        paths_file.write_text("\n".join(self.product_ids), encoding="utf-8")

        if embeddings_path is not None and self.embeddings is not None:
            embeddings_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(embeddings_path, self.embeddings)

        logger.info("Saved FAISS index (%d items) to %s", self.size, index_path)

    @classmethod
    def load(
        cls,
        index_path: Path,
        paths_file: Path,
        embeddings_path: Path | None = None,
    ) -> "FaissVectorStore":
        """Load a persisted FAISS index and its aligned product IDs."""
        if not index_path.is_file():
            raise VectorStoreError(f"FAISS index file not found: {index_path}")
        if not paths_file.is_file():
            raise VectorStoreError(f"Product ID mapping file not found: {paths_file}")

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise VectorStoreError(f"Failed to read FAISS index '{index_path}': {exc}") from exc

        lines = paths_file.read_text(encoding="utf-8").splitlines()
        product_ids = [_extract_product_id(line) for line in lines if line.strip()]

        if index.ntotal != len(product_ids):
            raise VectorStoreError(
                f"Index count ({index.ntotal}) does not match ID count ({len(product_ids)})."
            )

        embeddings: np.ndarray | None = None
        if embeddings_path is not None and embeddings_path.is_file():
            embeddings = cast(np.ndarray, np.load(embeddings_path).astype("float32"))

        logger.info("Loaded FAISS index with %d vectors from %s", len(product_ids), index_path)
        return cls(index=index, product_ids=product_ids, embeddings=embeddings)

    def search(self, query_vector: np.ndarray, top_k: int = 6) -> list[tuple[str, float]]:
        """Return top-k (product_id, cosine_similarity) pairs for a query vector."""
        if self.index is None or self.size == 0:
            raise VectorStoreError("Vector store is not initialized or is empty.")
        if top_k < 1:
            raise ValidationError("top_k must be at least 1.")

        k = min(top_k, self.size)
        query = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        scores, indices = self.index.search(query, k)

        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0], strict=True):
            if idx < 0 or idx >= self.size:
                continue
            results.append((self.product_ids[int(idx)], float(score)))
        return results
