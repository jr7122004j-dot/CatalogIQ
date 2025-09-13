"""Streamlit tab for zero-shot hierarchical product classification."""

import streamlit as st
from PIL import Image

from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError


def render_classification_tab(engine: CatalogIQEngine) -> None:
    """Render zero-shot 3-level product category classification."""
    st.subheader("Zero-Shot Product Classifier")
    st.caption(
        "Upload any product photo to predict Gender > Master Category > Sub-Category "
        "without labeled training data."
    )

    uploaded = st.file_uploader(
        "Upload product image to classify",
        type=["jpg", "jpeg", "png", "webp"],
        key="classifier_uploader",
    )
    if uploaded is None:
        return

    image = Image.open(uploaded).convert("RGB")
    col_img, col_res = st.columns([1, 2])
    with col_img:
        st.image(image, caption="Uploaded Product", use_container_width=True)

    with col_res:
        if st.button("Classify Product", type="primary"):
            try:
                with st.spinner("Running zero-shot CLIP classification..."):
                    pred = engine.classify_image(image, top_k=3)

                st.success(f"**Prediction:** {pred.hierarchy}")
                st.metric("Confidence", f"{pred.confidence:.1%}")

                st.markdown("**Top Predictions**")
                for label, prob in pred.alternatives:
                    st.write(f"{label} — **{prob:.1%}**")
                    st.progress(min(1.0, max(0.0, prob)))
            except CatalogIQError as exc:
                st.error(str(exc))
