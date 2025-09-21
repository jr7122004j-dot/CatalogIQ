"""Complementary and similar product recommendation service for CatalogIQ."""

from catalogiq.embeddings import CLIPEmbedder
from catalogiq.errors import CatalogDataError, ValidationError, VectorStoreError
from catalogiq.logging_config import get_logger
from catalogiq.models import ProductItem, RecommendationGroup, SearchResult
from catalogiq.vector_store import FaissVectorStore

logger = get_logger(__name__)

COMPLEMENTARY_CATEGORIES: dict[str, list[str]] = {
    "Topwear": ["Bottomwear", "Shoes", "Watches", "Bags"],
    "Bottomwear": ["Topwear", "Shoes", "Watches", "Belts"],
    "Shoes": ["Socks", "Watches", "Bags", "Sunglasses", "Belts"],
    "Casual Shoes": ["Socks", "Watches", "Backpacks", "Caps"],
    "Sports Shoes": ["Socks", "Sports Accessories", "Caps", "Shorts"],
    "Formal Shoes": ["Belts", "Watches", "Ties", "Socks"],
    "Sandals": ["Sunglasses", "Bags", "Jewellery"],
    "Tops": ["Trousers", "Jeans", "Skirts", "Belts"],
    "Shirts": ["Trousers", "Belts", "Watches", "Ties"],
    "Tshirts": ["Jeans", "Track Pants", "Caps", "Backpacks"],
    "Jeans": ["Shirts", "Tshirts", "Belts", "Shoes"],
    "Watches": ["Topwear", "Shirts", "Shoes", "Bags", "Belts"],
    "Bags": ["Shoes", "Wallets", "Watches", "Sunglasses"],
    "Sunglasses": ["Caps", "Shoes", "Bags"],
    "Dress": ["Shoes", "Bags", "Watches", "Jewellery"],
    "Dresses": ["Handbags", "Heels", "Jewellery", "Sunglasses"],
}

_DEFAULT_COMPLEMENTARY = ["Watches", "Bags", "Shoes"]


class RecommendationService:
    """Generates visually similar and cross-category complementary product recommendations."""

    def __init__(
        self,
        embedder: CLIPEmbedder,
        vector_store: FaissVectorStore,
        catalog: dict[str, ProductItem],
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.catalog = catalog
        self._id_to_row: dict[str, int] = {
            pid: idx for idx, pid in enumerate(vector_store.product_ids)
        }

    def _get_product_or_raise(self, product_id: str) -> ProductItem:
        product = self.catalog.get(product_id)
        if product is None:
            raise CatalogDataError(f"Product '{product_id}' not found in catalog.")
        return product

    def recommend_similar(self, product_id: str, top_k: int = 6) -> list[SearchResult]:
        """Return top-k visually similar products excluding the source product itself."""
        if top_k < 1:
            raise ValidationError("top_k must be at least 1.")
        self._get_product_or_raise(product_id)

        row_idx = self._id_to_row.get(product_id)
        if row_idx is None or self.vector_store.embeddings is None:
            raise VectorStoreError(
                f"Embedding vector for product '{product_id}' is not available in the store."
            )

        query_vec = self.vector_store.embeddings[row_idx]
        hits = self.vector_store.search(query_vec, top_k=top_k + 1)

        results: list[SearchResult] = []
        for hit_id, raw_score in hits:
            if hit_id == product_id:
                continue
            item = self.catalog.get(
                hit_id,
                ProductItem(product_id=hit_id, title=f"Product {hit_id}"),
            )
            clamped = max(-1.0, min(1.0, float(raw_score)))
            results.append(SearchResult(product=item, score=clamped))
            if len(results) >= top_k:
                break
        return results

    def recommend_complementary(
        self,
        product_id: str,
        per_category: int = 3,
    ) -> list[RecommendationGroup]:
        """Recommend complementary items across curated cross-category pairings."""
        if per_category < 1:
            raise ValidationError("per_category must be at least 1.")
        source = self._get_product_or_raise(product_id)

        targets = COMPLEMENTARY_CATEGORIES.get(
            source.sub_category,
            COMPLEMENTARY_CATEGORIES.get(source.article_type, _DEFAULT_COMPLEMENTARY),
        )

        groups: list[RecommendationGroup] = []
        fetch_k = max(25, per_category * 10)

        for target_cat in targets:
            if target_cat.lower() == source.sub_category.lower():
                continue

            prompt = f"{source.gender} {source.usage} {target_cat}".strip()
            query_vec = self.embedder.encode_text(prompt)
            hits = self.vector_store.search(query_vec, top_k=fetch_k)

            matched_items: list[SearchResult] = []
            for hit_id, raw_score in hits:
                if hit_id == product_id:
                    continue
                candidate = self.catalog.get(hit_id)
                if candidate is None:
                    continue
                if (
                    candidate.sub_category.lower() == target_cat.lower()
                    or candidate.article_type.lower() == target_cat.lower()
                ):
                    clamped = max(-1.0, min(1.0, float(raw_score)))
                    matched_items.append(SearchResult(product=candidate, score=clamped))
                    if len(matched_items) >= per_category:
                        break

            if matched_items:
                groups.append(
                    RecommendationGroup(target_category=target_cat, items=matched_items)
                )

        logger.debug(
            "Generated %d complementary recommendation groups for product '%s'",
            len(groups),
            product_id,
        )
        return groups
