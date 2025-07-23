"""Catalog metadata CSV and product image loading utilities."""

from pathlib import Path
from typing import cast

import pandas as pd
from PIL import Image, UnidentifiedImageError

from catalogiq.errors import CatalogDataError
from catalogiq.logging_config import get_logger
from catalogiq.models import ProductItem

logger = get_logger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _clean_str(value: object, default: str = "") -> str:
    """Convert a potentially NaN/None cell value into a clean string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    text = str(value).strip()
    return default if text.lower() == "nan" else text


def _resolve_image_path(product_id: str, images_dir: Path | None) -> str | None:
    """Find an existing image file for a product ID if images_dir is available."""
    if images_dir is None or not images_dir.exists():
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = images_dir / f"{product_id}{ext}"
        if candidate.is_file():
            return str(candidate)
    return None


def load_catalog(
    csv_path: Path,
    images_dir: Path | None = None,
) -> dict[str, ProductItem]:
    """Load product catalog metadata from styles.csv into a product_id -> ProductItem map."""
    if not csv_path.is_file():
        raise CatalogDataError(f"Catalog CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, on_bad_lines="skip")
    except Exception as exc:
        raise CatalogDataError(f"Failed to read catalog CSV '{csv_path}': {exc}") from exc

    if "id" not in df.columns:
        raise CatalogDataError(f"Catalog CSV '{csv_path}' is missing required 'id' column.")

    catalog: dict[str, ProductItem] = {}
    for _, row in df.iterrows():
        raw_id = row.get("id")
        if raw_id is None or pd.isna(raw_id):
            continue
        product_id = str(int(raw_id)) if isinstance(raw_id, float) else str(raw_id).strip()
        if not product_id:
            continue

        catalog[product_id] = ProductItem(
            product_id=product_id,
            title=_clean_str(row.get("productDisplayName")),
            gender=_clean_str(row.get("gender"), default="Unisex"),
            master_category=_clean_str(row.get("masterCategory")),
            sub_category=_clean_str(row.get("subCategory")),
            article_type=_clean_str(row.get("articleType")),
            base_colour=_clean_str(row.get("baseColour")),
            season=_clean_str(row.get("season")),
            usage=_clean_str(row.get("usage")),
            image_path=_resolve_image_path(product_id, images_dir),
        )

    logger.info("Loaded %d products from %s", len(catalog), csv_path)
    return catalog


def list_image_files(images_dir: Path) -> list[Path]:
    """Return sorted product image paths inside images_dir."""
    if not images_dir.is_dir():
        raise CatalogDataError(f"Images directory not found: {images_dir}")

    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )


def load_image(image_path: Path) -> Image.Image:
    """Open an image file and convert it to RGB mode."""
    if not image_path.is_file():
        raise CatalogDataError(f"Image file not found: {image_path}")
    try:
        with Image.open(image_path) as img:
            return cast(Image.Image, img.convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise CatalogDataError(f"Cannot decode image '{image_path}': {exc}") from exc
