"""Unified CatalogIQEngine facade coordinating all catalog intelligence services."""

from pathlib import Path

from PIL import Image

from catalogiq.classification import ZeroShotClassifier
from catalogiq.config import CatalogIQSettings, get_settings
from catalogiq.data_loader import list_image_files, load_catalog
from catalogiq.duplicate_detection import DuplicateDetector
from catalogiq.embeddings import CLIPEmbedder
from catalogiq.logging_config import get_logger
from catalogiq.models import (
    ClassificationPrediction,
    DuplicateCluster,
    ProductItem,
    RecommendationGroup,
    SearchResult,
)
from catalogiq.recommendation import RecommendationService
from catalogiq.search import SearchService
from catalogiq.vector_store import FaissVectorStore

logger = get_logger(__name__)


class CatalogIQEngine:
    """High-level orchestrator exposing search, recommendations, dedup, and classification."""

    def __init__(
        self,
        settings: CatalogIQSettings | None = None,
        embedder: CLIPEmbedder | None = None,
        vector_store: FaissVectorStore | None = None,
        catalog: dict[str, ProductItem] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or CLIPEmbedder(
            model_name=self.settings.clip_model_name,
            pretrained=self.settings.clip_pretrained,
        )
        self.vector_store = vector_store or FaissVectorStore()
        self.catalog: dict[str, ProductItem] = catalog if catalog is not None else {}

        self._search = SearchService(self.embedder, self.vector_store, self.catalog)
        self._recommender = RecommendationService(self.embedder, self.vector_store, self.catalog)
        self._dedup = DuplicateDetector(self.vector_store, self.catalog)
        self._classifier = ZeroShotClassifier(self.embedder)

    @classmethod
    def from_settings(cls, settings: CatalogIQSettings | None = None) -> "CatalogIQEngine":
        """Load catalog metadata and persisted FAISS index from configured paths."""
        cfg = settings or get_settings()
        catalog = load_catalog(cfg.styles_csv_path, images_dir=cfg.images_dir)
        store = FaissVectorStore.load(
            index_path=cfg.faiss_index_path,
            paths_file=cfg.image_paths_file,
            embeddings_path=cfg.embeddings_path,
        )
        logger.info("CatalogIQEngine initialized with %d indexed items", store.size)
        return cls(settings=cfg, vector_store=store, catalog=catalog)

    def build_index(self, max_images: int | None = None) -> int:
        """Encode product images, build the FAISS index, and persist artifacts to disk."""
        image_paths = list_image_files(self.settings.images_dir)
        if max_images is not None:
            image_paths = image_paths[:max_images]

        vectors, valid_paths = self.embedder.encode_image_paths(image_paths)
        product_ids = [Path(p).stem for p in valid_paths]

        self.vector_store.build(vectors, product_ids)
        self.vector_store.save(
            index_path=self.settings.faiss_index_path,
            paths_file=self.settings.image_paths_file,
            embeddings_path=self.settings.embeddings_path,
        )
        return self.vector_store.size

    def search_text(
        self,
        query: str,
        top_k: int | None = None,
        gender: str | None = None,
        master_category: str | None = None,
    ) -> list[SearchResult]:
        """Search the catalog with a natural-language text query."""
        k = top_k if top_k is not None else self.settings.default_top_k
        return self._search.search_by_text(
            query, top_k=k, gender=gender, master_category=master_category
        )

    def search_image(
        self,
        image: Image.Image,
        top_k: int | None = None,
        gender: str | None = None,
        master_category: str | None = None,
    ) -> list[SearchResult]:
        """Search the catalog using a product image."""
        k = top_k if top_k is not None else self.settings.default_top_k
        return self._search.search_by_image(
            image, top_k=k, gender=gender, master_category=master_category
        )

    def recommend_similar(self, product_id: str, top_k: int | None = None) -> list[SearchResult]:
        """Return visually similar products for a given product ID."""
        k = top_k if top_k is not None else self.settings.default_top_k
        return self._recommender.recommend_similar(product_id, top_k=k)

    def recommend_complementary(
        self,
        product_id: str,
        per_category: int = 3,
    ) -> list[RecommendationGroup]:
        """Return cross-category complementary recommendations for a product ID."""
        return self._recommender.recommend_complementary(product_id, per_category=per_category)

    def find_duplicates(
        self,
        threshold: float | None = None,
        max_items: int | None = None,
    ) -> list[DuplicateCluster]:
        """Detect near-duplicate product clusters."""
        t = threshold if threshold is not None else self.settings.duplicate_threshold
        return self._dedup.find_duplicate_clusters(threshold=t, max_items=max_items)

    def classify_image(self, image: Image.Image, top_k: int = 3) -> ClassificationPrediction:
        """Predict 3-level hierarchy for an uploaded product image."""
        return self._classifier.classify(image, top_k=top_k)
