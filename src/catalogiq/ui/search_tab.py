"""Streamlit tab for multimodal text and visual image product search."""

import streamlit as st
from PIL import Image

from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError
from catalogiq.ui.components import render_product_grid


def render_search_tab(engine: CatalogIQEngine) -> None:
    """Render the multimodal text and image search interface."""
    st.subheader("Multimodal Product Search")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        mode = st.radio(
            "Search mode",
            options=["Text Query", "Upload Image"],
            horizontal=True,
        )
    with col2:
        gender_choice = st.selectbox("Gender filter", ["All", "Men", "Women", "Unisex"])
    with col3:
        category_choice = st.selectbox(
            "Category filter", ["All", "Apparel", "Footwear", "Accessories"]
        )

    top_k = st.slider("Number of results", min_value=3, max_value=18, value=6, step=3)
    gender = None if gender_choice == "All" else gender_choice
    category = None if category_choice == "All" else category_choice

    if mode == "Text Query":
        query = st.text_input(
            "Describe what you are looking for",
            placeholder="e.g., navy blue casual cotton shirt",
        )
        if st.button("Search Catalog", type="primary") and query.strip():
            try:
                with st.spinner("Searching catalog..."):
                    results = engine.search_text(
                        query, top_k=top_k, gender=gender, master_category=category
                    )
                render_product_grid(results)
            except CatalogIQError as exc:
                st.error(str(exc))
    else:
        uploaded = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Query Image", width=220)
            if st.button("Find Similar Products", type="primary"):
                try:
                    with st.spinner("Matching visual features..."):
                        results = engine.search_image(
                            image, top_k=top_k, gender=gender, master_category=category
                        )
                    render_product_grid(results)
                except CatalogIQError as exc:
                    st.error(str(exc))
