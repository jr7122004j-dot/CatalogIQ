# CatalogIQ Architecture

CatalogIQ is an AI-driven product catalog enrichment and analytics platform built around multimodal vision-language embeddings (**CLIP**) and fast vector similarity search (**FAISS**).

---

## Core Capabilities

1. **Natural Language Product Search** — Semantic text-to-product retrieval using shared vision-language embeddings.
2. **Visual Image Search** — Upload a product photo to retrieve visually similar catalog items in sub-millisecond time.
3. **Complementary Recommendations** — Cross-category outfit and accessory matching combining embedding similarity with curated category pairings.
4. **Duplicate Detection** — Cosine-similarity clustering to flag near-identical catalog listings and generate a `KEEP / REMOVE` deduplication plan.
5. **Zero-Shot Product Classification** — Hierarchical 3-level category prediction (`Gender > Master Category > Sub-Category`) without task-specific training data.

---

## System Data Flow

```mermaid
flowchart TD
    Q["User Input (Text Query or Product Image)"] --> E["CLIP Encoder (ViT-B/32)"]
    E --> N["L2-Normalized 512-d Vector"]
    N --> F["FAISS Index (IndexFlatIP)"]
    F --> S["Text & Image Search"]
    F --> R["Complementary Recommendations"]
    F --> D["Duplicate Clustering"]
    E --> C["Zero-Shot Classification"]
```

---

## Package Structure (`src/catalogiq/`)

| Module | Responsibility |
|---|---|
| `config.py` | Typed application settings via `pydantic-settings` and `.env` support |
| `models.py` | Pydantic schemas for products, search hits, recommendations, duplicate clusters, and classifications |
| `errors.py` | Domain-specific exception hierarchy (`CatalogIQError` and subclasses) |
| `logging_config.py` | Structured logging configuration |
| `data_loader.py` | Catalog metadata (`styles.csv`) and product image loading/validation |
| `embeddings.py` | Multimodal CLIP text/image encoder with L2 normalization |
| `vector_store.py` | FAISS index creation, persistence, loading, and nearest-neighbor queries |
| `search.py` | Text and image semantic search service |
| `recommendation.py` | Similar and cross-category complementary product recommendations |
| `duplicate_detection.py` | Similarity-based duplicate clustering and deduplication plan builder |
| `classification.py` | Zero-shot 3-level hierarchical product classifier |
| `engine.py` | Unified `CatalogIQEngine` facade coordinating all services |
| `ui/` | Streamlit presentation layer decoupled from core business logic |

---

## Key Design Decisions

- **Cosine Similarity via Inner Product:** Embeddings are L2-normalized before indexing so FAISS `IndexFlatIP` computes exact cosine similarity efficiently.
- **Decoupled UI & Engine:** All ML, vector search, and business logic live in testable Python modules under `src/catalogiq/`, while Streamlit code only handles rendering and user interaction.
- **Typed Contracts:** `pydantic` models and `pydantic-settings` enforce strict validation at module boundaries and configuration load time.
