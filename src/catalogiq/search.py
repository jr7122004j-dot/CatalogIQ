"""Semantic text and visual image search service for CatalogIQ."""

from PIL import Image

from catalogiq.embeddings import CLIPEmbedder
from catalogiq.errors import ValidationError
from catalogiq.logging_config import get_logger
from catalogiq.models import ProductItem, SearchResult
from catalogiq.vector_store import FaissVectorStore

logger = get_logger(__name__)


def _matches_filters(
    product: ProductItem,
    gender: str | None,
    master_category: str | None,
) -> bool:
    """Return True if product satisfies optional gender and category filters."""
    if gender and product.gender.lower() != gender.strip().lower():
        return False
    if master_category and product.master_category.lower() != master_category.strip().lower():
        return False
    return True


class SearchService:
    """Provides multimodal text-to-product and image-to-product semantic search."""

    def __init__(
        self,
        embedder: CLIPEmbedder,
        vector_store: FaissVectorStore,
        catalog: dict[str, ProductItem],
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.catalog = catalog

    def _hydrate_results(
        self,
        hits: list[tuple[str, float]],
        top_k: int,
        gender: str | None = None,
        master_category: str | None = None,
    ) -> list[SearchResult]:
        """Map raw (product_id, score) pairs to filtered SearchResult objects."""
        results: list[SearchResult] = []
        for product_id, raw_score in hits:
            product = self.catalog.get(
                product_id,
                ProductItem(product_id=product_id, title=f"Product {product_id}"),
            )
            if not _matches_filters(product, gender, master_category):
                continue

            clamped_score = max(-1.0, min(1.0, float(raw_score)))
            results.append(SearchResult(product=product, score=clamped_score))
            if len(results) >= top_k:
                break
        return results

    def search_by_text(
        self,
        query: str,
        top_k: int = 6,
        gender: str | None = None,
        master_category: str | None = None,
    ) -> list[SearchResult]:
        """Search the catalog using a natural-language text query."""
        if top_k < 1:
            raise ValidationError("top_k must be at least 1.")

        query_vec = self.embedder.encode_text(query)
        fetch_k = top_k * 5 if (gender or master_category) else top_k
        hits = self.vector_store.search(query_vec, top_k=fetch_k)
        logger.debug("Text search '%s' returned %d raw hits", query, len(hits))
        return self._hydrate_results(
            hits, top_k=top_k, gender=gender, master_category=master_category
        )

    def search_by_image(
        self,
        image: Image.Image,
        top_k: int = 6,
        gender: str | None = None,
        master_category: str | None = None,
    ) -> list[SearchResult]:
        """Search the catalog using an uploaded product image."""
        if top_k < 1:
            raise ValidationError("top_k must be at least 1.")

        query_vec = self.embedder.encode_image(image)
        fetch_k = top_k * 5 if (gender or master_category) else top_k
        hits = self.vector_store.search(query_vec, top_k=fetch_k)
        logger.debug("Image search returned %d raw hits", len(hits))
        return self._hydrate_results(
            hits, top_k=top_k, gender=gender, master_category=master_category
        )
