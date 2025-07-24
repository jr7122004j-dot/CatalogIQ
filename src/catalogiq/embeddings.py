"""Multimodal CLIP embedding encoder for product images and text queries."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import open_clip
import torch
from PIL import Image

from catalogiq.data_loader import load_image
from catalogiq.errors import CatalogDataError, EmbeddingError, ValidationError
from catalogiq.logging_config import get_logger

logger = get_logger(__name__)


def _l2_normalize(features: torch.Tensor) -> np.ndarray:
    """L2-normalize a PyTorch feature tensor and return a float32 NumPy array."""
    norms = features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    normalized = features / norms
    return cast(np.ndarray, normalized.cpu().numpy().astype("float32"))


class CLIPEmbedder:
    """Encodes images and text into L2-normalized CLIP embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Any = None
        self._preprocess: Callable[[Image.Image], torch.Tensor] | None = None
        self._tokenizer: Callable[[list[str]], torch.Tensor] | None = None

    def _ensure_loaded(self) -> None:
        """Lazily load CLIP model weights, preprocessor, and tokenizer."""
        if self._model is not None:
            return
        try:
            logger.info(
                "Loading CLIP model %s (%s) on %s",
                self.model_name,
                self.pretrained,
                self.device,
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load CLIP model '{self.model_name}': {exc}"
            ) from exc

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Return a 1D L2-normalized float32 embedding for a PIL image."""
        self._ensure_loaded()
        assert self._preprocess is not None
        try:
            rgb_image = image.convert("RGB")
            tensor = self._preprocess(rgb_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self._model.encode_image(tensor)
            return cast(np.ndarray, _l2_normalize(features).flatten())
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode image: {exc}") from exc

    def encode_text(self, text: str) -> np.ndarray:
        """Return a 1D L2-normalized float32 embedding for a single text query."""
        cleaned = text.strip()
        if not cleaned:
            raise ValidationError("Text query must not be empty.")
        return cast(np.ndarray, self.encode_texts([cleaned])[0])

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return a 2D (N, D) L2-normalized float32 array for a list of text prompts."""
        if not texts:
            raise ValidationError("Text list must not be empty.")
        self._ensure_loaded()
        assert self._tokenizer is not None
        try:
            tokens = self._tokenizer(texts).to(self.device)
            with torch.no_grad():
                features = self._model.encode_text(tokens)
            return _l2_normalize(features)
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode text prompts: {exc}") from exc

    def encode_image_paths(
        self,
        image_paths: list[Path],
        batch_size: int = 32,
    ) -> tuple[np.ndarray, list[str]]:
        """Batch-encode image files, skipping corrupted files with a warning."""
        if not image_paths:
            raise ValidationError("No image paths provided for embedding.")

        self._ensure_loaded()
        assert self._preprocess is not None

        all_vectors: list[np.ndarray] = []
        valid_paths: list[str] = []

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            batch_valid: list[str] = []

            for path in batch_paths:
                try:
                    img = load_image(path)
                    tensors.append(self._preprocess(img))
                    batch_valid.append(str(path))
                except CatalogDataError as exc:
                    logger.warning("Skipping unreadable image '%s': %s", path, exc)

            if not tensors:
                continue

            batch_tensor = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                features = self._model.encode_image(batch_tensor)
            all_vectors.append(_l2_normalize(features))
            valid_paths.extend(batch_valid)

        if not all_vectors:
            raise EmbeddingError("No valid images could be encoded.")

        return np.vstack(all_vectors).astype("float32"), valid_paths
