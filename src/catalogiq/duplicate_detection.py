"""Visual duplicate product detection and deduplication planner."""

from collections import deque

import numpy as np

from catalogiq.errors import ValidationError, VectorStoreError
from catalogiq.logging_config import get_logger
from catalogiq.models import DuplicateCluster, DuplicateEntry, ProductItem
from catalogiq.vector_store import FaissVectorStore

logger = get_logger(__name__)


class DuplicateDetector:
    """Clusters visually near-identical catalog products using cosine similarity."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        catalog: dict[str, ProductItem],
    ) -> None:
        self.vector_store = vector_store
        self.catalog = catalog

    def find_duplicate_clusters(
        self,
        threshold: float = 0.92,
        max_items: int | None = None,
    ) -> list[DuplicateCluster]:
        """Group near-duplicate products into KEEP/REMOVE deduplication clusters."""
        if not 0.5 <= threshold <= 1.0:
            raise ValidationError("threshold must be between 0.5 and 1.0.")
        if self.vector_store.embeddings is None or self.vector_store.size == 0:
            raise VectorStoreError("Embeddings matrix is required for duplicate detection.")

        vectors = self.vector_store.embeddings
        product_ids = self.vector_store.product_ids
        if max_items is not None:
            if max_items < 2:
                raise ValidationError("max_items must be at least 2.")
            vectors = vectors[:max_items]
            product_ids = product_ids[:max_items]

        n = len(product_ids)
        if n < 2:
            return []

        # L2-normalized vectors: dot product equals cosine similarity
        sim_matrix = np.clip(vectors @ vectors.T, 0.0, 1.0)
        visited = [False] * n
        clusters: list[DuplicateCluster] = []

        for start in range(n):
            if visited[start]:
                continue
            visited[start] = True
            component: list[int] = [start]
            queue: deque[int] = deque([start])

            while queue:
                current = queue.popleft()
                neighbors = np.where(sim_matrix[current] >= threshold)[0]
                for neighbor in neighbors:
                    nb_idx = int(neighbor)
                    if not visited[nb_idx]:
                        visited[nb_idx] = True
                        component.append(nb_idx)
                        queue.append(nb_idx)

            if len(component) < 2:
                continue

            anchor_idx = component[0]
            entries: list[DuplicateEntry] = []
            for pos, idx in enumerate(component):
                pid = product_ids[idx]
                product = self.catalog.get(
                    pid,
                    ProductItem(product_id=pid, title=f"Product {pid}"),
                )
                sim = 1.0 if pos == 0 else float(sim_matrix[anchor_idx, idx])
                entries.append(
                    DuplicateEntry(
                        product=product,
                        similarity=max(0.0, min(1.0, sim)),
                        action="KEEP" if pos == 0 else "REMOVE",
                    )
                )

            clusters.append(DuplicateCluster(cluster_id=len(clusters) + 1, entries=entries))

        logger.info("Detected %d duplicate clusters at threshold %.2f", len(clusters), threshold)
        return clusters

    @staticmethod
    def summarize_plan(clusters: list[DuplicateCluster]) -> dict[str, int]:
        """Return summary counts for total clusters, items to keep, and items to remove."""
        keep_count = sum(
            1 for c in clusters for entry in c.entries if entry.action == "KEEP"
        )
        remove_count = sum(
            1 for c in clusters for entry in c.entries if entry.action == "REMOVE"
        )
        return {
            "total_clusters": len(clusters),
            "items_to_keep": keep_count,
            "items_to_remove": remove_count,
        }
