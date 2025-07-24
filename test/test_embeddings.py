"""Unit tests for CatalogIQ CLIP multimodal embedding encoder."""

import pytest
import torch
from PIL import Image

from catalogiq.embeddings import CLIPEmbedder
from catalogiq.errors import EmbeddingError, ValidationError


class _FakeCLIPModel:
    def eval(self) -> None:
        return None

    def encode_image(self, tensor: torch.Tensor) -> torch.Tensor:
        batch = tensor.shape[0]
        return torch.tensor([[3.0, 4.0, 0.0, 0.0]] * batch, dtype=torch.float32)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        batch = tokens.shape[0]
        return torch.tensor([[0.0, 3.0, 4.0, 0.0]] * batch, dtype=torch.float32)


def _fake_preprocess(img: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 4, 4), dtype=torch.float32)


def _fake_tokenizer(texts: list[str]) -> torch.Tensor:
    return torch.ones((len(texts), 5), dtype=torch.long)


@pytest.fixture
def patched_embedder(monkeypatch) -> CLIPEmbedder:
    monkeypatch.setattr(
        "catalogiq.embeddings.open_clip.create_model_and_transforms",
        lambda *args, **kwargs: (_FakeCLIPModel(), None, _fake_preprocess),
    )
    monkeypatch.setattr(
        "catalogiq.embeddings.open_clip.get_tokenizer",
        lambda *args, **kwargs: _fake_tokenizer,
    )
    return CLIPEmbedder(device="cpu")


def test_encode_image_and_text_normalized(patched_embedder: CLIPEmbedder):
    img = Image.new("RGB", (10, 10), color="red")
    img_vec = patched_embedder.encode_image(img)
    txt_vec = patched_embedder.encode_text("red shirt")

    assert img_vec.shape == (4,)
    assert pytest.approx(float((img_vec**2).sum()), rel=1e-5) == 1.0
    assert txt_vec.shape == (4,)
    assert pytest.approx(float((txt_vec**2).sum()), rel=1e-5) == 1.0


def test_encode_text_validation(patched_embedder: CLIPEmbedder):
    with pytest.raises(ValidationError):
        patched_embedder.encode_text("   ")
    with pytest.raises(ValidationError):
        patched_embedder.encode_texts([])


def test_encode_image_paths_skips_corrupt(tmp_path, patched_embedder: CLIPEmbedder):
    good = tmp_path / "1.jpg"
    bad = tmp_path / "2.jpg"
    Image.new("RGB", (8, 8)).save(good)
    bad.write_bytes(b"corrupt")

    vectors, valid_paths = patched_embedder.encode_image_paths([good, bad], batch_size=1)
    assert vectors.shape == (1, 4)
    assert valid_paths == [str(good)]

    with pytest.raises(EmbeddingError):
        patched_embedder.encode_image_paths([bad])


def test_load_failure_raises_embedding_error(monkeypatch):
    monkeypatch.setattr(
        "catalogiq.embeddings.open_clip.create_model_and_transforms",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("network down")),
    )
    embedder = CLIPEmbedder(device="cpu")
    with pytest.raises(EmbeddingError):
        embedder.encode_text("shoes")
