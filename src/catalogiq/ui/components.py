"""Reusable Streamlit product card and grid rendering components."""

from pathlib import Path

import streamlit as st

from catalogiq.models import ProductItem, SearchResult


def render_product_card(product: ProductItem, score: float | None = None) -> None:
    """Render a single catalog product card with optional similarity score."""
    with st.container(border=True):
        if product.image_path and Path(product.image_path).is_file():
            st.image(product.image_path, use_container_width=True)
        else:
            st.caption("No image available")

        st.markdown(f"**{product.title or f'Product {product.product_id}'}**")
        meta_parts = [
            part
            for part in (product.gender, product.master_category, product.sub_category)
            if part
        ]
        if meta_parts:
            st.caption(" · ".join(meta_parts))

        if score is not None:
            st.markdown(
                f'<span class="catalogiq-badge">Match: {score:.1%}</span>',
                unsafe_allow_html=True,
            )


def render_product_grid(results: list[SearchResult], columns: int = 3) -> None:
    """Render a list of SearchResult items in a responsive multi-column grid."""
    if not results:
        st.info("No matching products found.")
        return

    cols = st.columns(columns)
    for idx, item in enumerate(results):
        with cols[idx % columns]:
            render_product_card(item.product, score=item.score)
