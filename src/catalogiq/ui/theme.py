"""Custom Streamlit styling and theme helpers for CatalogIQ."""

import streamlit as st

_CUSTOM_CSS = """
<style>
.catalogiq-hero {
    padding: 1rem 1.25rem;
    border-radius: 0.75rem;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    margin-bottom: 1rem;
}
.catalogiq-hero h1 {
    margin: 0;
    font-size: 1.75rem;
}
.catalogiq-hero p {
    margin: 0.35rem 0 0 0;
    color: #cbd5e1;
}
.catalogiq-badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #e0f2fe;
    color: #0369a1;
}
</style>
"""


def apply_theme() -> None:
    """Apply CatalogIQ page configuration and custom CSS styles."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render the top banner header for the application."""
    st.markdown(
        f'<div class="catalogiq-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
