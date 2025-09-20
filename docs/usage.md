# CatalogIQ Usage Guide

## 1. Environment Setup

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install CatalogIQ in editable mode with dev dependencies:
   ```powershell
   pip install -e ".[dev]"
   ```
3. Optional: copy `.env.example` to `.env` to customize paths, CLIP model, or thresholds:
   - `CATALOGIQ_DATA_DIR` (default: `data`)
   - `CATALOGIQ_CLIP_MODEL_NAME` (default: `ViT-B-32`)
   - `CATALOGIQ_DUPLICATE_THRESHOLD` (default: `0.92`)

---

## 2. Preparing Catalog Data

Place your catalog metadata and images in `data/`:
- `data/styles.csv` — product metadata (`id`, `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `usage`, `productDisplayName`)
- `data/images/` — product images named `<id>.jpg` (or `.png` / `.jpeg`)

---

## 3. CLI Commands

Check whether required files and index artifacts exist:
```powershell
catalogiq health
```

Build the CLIP + FAISS vector index (optionally limit to N images for quick testing):
```powershell
catalogiq build-index --max-images 500
```

---

## 4. Running the Web App

```powershell
streamlit run src/catalogiq/app.py
```
