# Changelog

All notable changes to **CatalogIQ** will be documented in this file.

## [0.1.0] - 2025-09-20

### Added
- Project scaffold, `pyproject.toml`, typed configuration (`pydantic-settings`), and structured logging.
- Domain exception hierarchy (`CatalogIQError`) and Pydantic v2 models.
- Catalog CSV and image loader with validation (`data_loader.py`).
- Multimodal CLIP encoder (`CLIPEmbedder`) and FAISS `IndexFlatIP` vector store (`FaissVectorStore`).
- Core intelligence services: semantic search, complementary recommendations, duplicate clustering, and zero-shot hierarchical classification.
- Unified `CatalogIQEngine` facade and `catalogiq` CLI (`health`, `build-index`).
- Modular Streamlit UI (`search_tab`, `recommendations_tab`, `duplicates_tab`, `classification_tab`).
- Unit test suite (`27` tests, >88% core coverage) and GitHub Actions CI workflow.
