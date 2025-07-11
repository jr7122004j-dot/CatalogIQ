"""Domain-specific exception hierarchy for CatalogIQ."""


class CatalogIQError(Exception):
    """Base exception for all CatalogIQ domain errors."""


class ConfigurationError(CatalogIQError):
    """Raised when application configuration or required paths are invalid."""


class CatalogDataError(CatalogIQError):
    """Raised when catalog metadata or product image files cannot be loaded."""


class EmbeddingError(CatalogIQError):
    """Raised when CLIP model initialization or embedding generation fails."""


class VectorStoreError(CatalogIQError):
    """Raised when FAISS index creation, loading, or querying fails."""


class ValidationError(CatalogIQError):
    """Raised when user input (query, image, or parameters) fails validation."""
