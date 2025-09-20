# CatalogIQ

An AI-driven product catalog enrichment and analytics platform powered by multimodal **CLIP** embeddings, **FAISS** vector similarity search, and **Streamlit**.

---

## Key Features

- **Natural Language Product Search:** Retrieve semantically matching products from queries like `"navy blue casual cotton shirt"` with optional gender and category filters.
- **Visual Image Search:** Upload any product photo to find visually similar catalog items using L2-normalized CLIP embeddings and FAISS `IndexFlatIP`.
- **Complementary Recommendations:** Suggests visually similar items plus cross-category pairings (e.g., Topwear → Bottomwear, Shoes, Watches, Bags).
- **Duplicate Product Audit:** Clusters near-identical catalog listings via cosine-similarity graph traversal and generates a `KEEP / REMOVE` deduplication plan.
- **Zero-Shot Hierarchical Classification:** Predicts a 3-level product taxonomy (`Gender > Master Category > Sub-Category`) without task-specific training data.

---

## Architecture & Tech Stack

- **Vision-Language Encoder:** PyTorch + `open-clip-torch` (`ViT-B-32`)
- **Vector Index:** Meta `faiss-cpu` (`IndexFlatIP` over unit-normalized vectors)
- **Validation & Config:** `pydantic` v2 + `pydantic-settings`
- **Web UI:** Streamlit (decoupled from core business logic via `CatalogIQEngine`)
- **Quality & CI:** `pytest` (88%+ core coverage), `mypy` strict type checking, `ruff`, GitHub Actions

See [docs/architecture.md](docs/architecture.md) for the full system diagram and module breakdown.

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install package and dev tools
pip install -e ".[dev]"

# 3. Copy environment template (optional)
copy .env.example .env

# 4. Place styles.csv and product images in data/, then build the FAISS index
catalogiq health
catalogiq build-index

# 5. Launch the Streamlit app
streamlit run src/catalogiq/app.py
```

See [docs/usage.md](docs/usage.md) for detailed CLI and configuration instructions.

---

## Development & Testing

```powershell
ruff check src test
mypy src
pytest -v
```
