"""Streamlit tab for duplicate product detection and deduplication planning."""

import io

import pandas as pd
import streamlit as st

from catalogiq.duplicate_detection import DuplicateDetector
from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError
from catalogiq.ui.components import render_product_card


def render_duplicates_tab(engine: CatalogIQEngine) -> None:
    """Render duplicate clustering controls and KEEP/REMOVE audit results."""
    st.subheader("Duplicate Product Audit")

    col1, col2 = st.columns(2)
    with col1:
        threshold = st.slider(
            "Cosine similarity threshold",
            min_value=0.80,
            max_value=0.99,
            value=float(engine.settings.duplicate_threshold),
            step=0.01,
        )
    with col2:
        max_items = st.number_input(
            "Max catalog items to scan",
            min_value=10,
            max_value=5000,
            value=500,
            step=50,
        )

    if st.button("Scan for Duplicates", type="primary"):
        try:
            with st.spinner("Clustering similar catalog listings..."):
                clusters = engine.find_duplicates(threshold=threshold, max_items=int(max_items))
                summary = DuplicateDetector.summarize_plan(clusters)

            m1, m2, m3 = st.columns(3)
            m1.metric("Duplicate Clusters", summary["total_clusters"])
            m2.metric("Items to KEEP", summary["items_to_keep"])
            m3.metric("Items to REMOVE", summary["items_to_remove"])

            if not clusters:
                st.success("No duplicate listings found at this threshold.")
                return

            plan_rows = [
                {
                    "cluster_id": c.cluster_id,
                    "action": entry.action,
                    "product_id": entry.product.product_id,
                    "title": entry.product.title,
                    "similarity": round(entry.similarity, 4),
                }
                for c in clusters
                for entry in c.entries
            ]
            csv_buf = io.StringIO()
            pd.DataFrame(plan_rows).to_csv(csv_buf, index=False)
            st.download_button(
                "Download Deduplication Plan (CSV)",
                data=csv_buf.getvalue(),
                file_name="catalogiq_dedup_plan.csv",
                mime="text/csv",
            )

            for cluster in clusters:
                with st.expander(f"Cluster #{cluster.cluster_id} ({len(cluster.entries)} items)"):
                    cols = st.columns(min(4, len(cluster.entries)))
                    for idx, entry in enumerate(cluster.entries):
                        with cols[idx % len(cols)]:
                            st.markdown(f"**Action: `{entry.action}`**")
                            render_product_card(entry.product, score=entry.similarity)
        except CatalogIQError as exc:
            st.error(str(exc))
