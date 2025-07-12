"""Typed application configuration for CatalogIQ using pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from catalogiq.errors import ConfigurationError


class CatalogIQSettings(BaseSettings):
    """Runtime settings for CatalogIQ loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="CATALOGIQ_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    images_dir: Path = Path("data/images")
    styles_csv_path: Path = Path("data/styles.csv")
    faiss_index_path: Path = Path("data/faiss.index")
    embeddings_path: Path = Path("data/embeddings.npy")
    image_paths_file: Path = Path("data/image_paths.txt")

    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    embedding_dim: int = Field(default=512, ge=64)

    default_top_k: int = Field(default=6, ge=1, le=50)
    duplicate_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    log_level: str = "INFO"

    def ensure_data_paths(self) -> None:
        """Verify that essential catalog data files exist, raising ConfigurationError otherwise."""
        missing = [
            str(path)
            for path in (self.styles_csv_path, self.images_dir)
            if not path.exists()
        ]
        if missing:
            raise ConfigurationError(
                f"Required catalog path(s) not found: {', '.join(missing)}"
            )


@lru_cache(maxsize=1)
def get_settings() -> CatalogIQSettings:
    """Return a cached CatalogIQSettings instance."""
    return CatalogIQSettings()
