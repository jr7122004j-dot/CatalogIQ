"""Streamlit tab for similar and complementary product recommendations."""

import streamlit as st

from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError
from catalogiq.ui.components import render_product_card, render_product_grid


def render_recommendations_tab(engine: CatalogIQEngine) -> None:
    """Render similar and cross-category complementary product recommendations."""
    st.subheader("Smart Recommendations")

    if not engine.catalog:
        st.warning("Catalog metadata is empty. Load or build the catalog index first.")
        return

    indexed_ids = [
        pid for pid in engine.vector_store.product_ids if pid in engine.catalog
    ][:200]
    if not indexed_ids:
        st.warning("No indexed products found in catalog. Run `catalogiq build-index` first.")
        return

    selected_id = st.selectbox(
        "Select a product",
        options=indexed_ids,
        format_func=lambda pid: f"{pid} — {engine.catalog[pid].title or 'Untitled'}",
    )

    if selected_id:
        col_left, col_right = st.columns([1, 3])
        with col_left:
            st.markdown("**Selected Product**")
            render_product_card(engine.catalog[selected_id])

        with col_right:
            if st.button("Generate Recommendations", type="primary"):
                try:
                    with st.spinner("Finding similar & complementary items..."):
                        similar = engine.recommend_similar(selected_id, top_k=3)
                        complementary = engine.recommend_complementary(selected_id, per_category=3)

                    st.markdown("#### Visually Similar Items")
                    render_product_grid(similar, columns=3)

                    st.markdown("#### Complementary Pairings")
                    if not complementary:
                        st.info("No complementary category matches found in the current index.")
                    for group in complementary:
                        st.markdown(f"**{group.target_category}**")
                        render_product_grid(group.items, columns=3)
                except CatalogIQError as exc:
                    st.error(str(exc))
