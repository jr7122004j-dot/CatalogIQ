"""Main Streamlit entrypoint for the CatalogIQ web application."""

import streamlit as st

from catalogiq.config import get_settings
from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError
from catalogiq.logging_config import configure_logging
from catalogiq.ui.classification_tab import render_classification_tab
from catalogiq.ui.duplicates_tab import render_duplicates_tab
from catalogiq.ui.recommendations_tab import render_recommendations_tab
from catalogiq.ui.search_tab import render_search_tab
from catalogiq.ui.theme import apply_theme, render_hero


@st.cache_resource
def _load_engine() -> CatalogIQEngine:
    """Load and cache CatalogIQEngine across Streamlit reruns."""
    settings = get_settings()
    configure_logging(settings.log_level)
    return CatalogIQEngine.from_settings(settings=settings)


def main() -> None:
    """Render the CatalogIQ Streamlit application."""
    st.set_page_config(
        page_title="CatalogIQ — Product Intelligence",
        page_icon="🛍️",
        layout="wide",
    )
    apply_theme()
    render_hero(
        "CatalogIQ",
        "Multimodal product search, complementary recommendations, "
        "duplicate audit, and zero-shot classification.",
    )

    try:
        engine = _load_engine()
    except CatalogIQError as exc:
        st.warning(f"Catalog index is not ready yet: {exc}")
        st.info(
            "Place `styles.csv` and product images in `data/`, then run "
            "`catalogiq build-index` to generate the FAISS index."
        )
        return

    tab_search, tab_rec, tab_dupes, tab_cls = st.tabs(
        [
            "🔍 Search",
            "💡 Recommendations",
            "🔁 Duplicate Audit",
            "🏷️ Classifier",
        ]
    )
    with tab_search:
        render_search_tab(engine)
    with tab_rec:
        render_recommendations_tab(engine)
    with tab_dupes:
        render_duplicates_tab(engine)
    with tab_cls:
        render_classification_tab(engine)


if __name__ == "__main__":
    main()
